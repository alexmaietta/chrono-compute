// SPDX-License-Identifier: BSD-3-Clause

#include "chrono_compute/runtime/utils/Reduce.h"

#include <vector>

#include "Reduce_kernels.h"
#include "chrono_compute/runtime/array/Array.h"
#include "chrono_compute/runtime/array/tape/GradientSums.h"
#include "chrono_compute/runtime/array/tape/TapeRecording.h"
#include "chrono_compute/runtime/core/Error.h"
#include "chrono_compute/runtime/device/Stream.h"
#include "chrono_compute/runtime/device/TypedKernel.h"
#include "chrono_compute/runtime/utils/LimitItems.h"
#include "chrono_compute/runtime/utils/Reduction.h"
#include "chrono_compute/runtime/utils/SortKeys.h"
#include "chrono_compute/runtime/utils/cpu/CpuReduce.h"
#include "chrono_compute/runtime/utils/kernels/ReductionLanes.h"

namespace chrono_compute::utils {

namespace {

template <typename SumParameters, typename MultiplyParameters>
struct ReductionKernels {
    TypedKernel<SumParameters> sum;
    TypedKernel<MultiplyParameters> multiply;
};

template <typename SumParameters, typename MultiplyParameters>
ReductionKernels(TypedKernel<SumParameters>, TypedKernel<MultiplyParameters>)
    -> ReductionKernels<SumParameters, MultiplyParameters>;

struct CountedItems {
    ReducedItems reduced;
    ItemLimit limit;
    std::optional<Array<int32_t>> device_count;
};

CountedItems CountReducedItems(
    const AnyArray& values,
    const std::optional<ItemCount>& count,
    std::optional<int32_t> axis,
    const Stream& stream
)
{
    const ReducedItems extent = ResolveItems(values, axis);
    const ItemLimit limit = LimitItems(count, static_cast<size_t>(extent.count), stream);
    return {{extent.axis, limit.capacity}, limit, count ? count->GetDeviceCount() : std::nullopt};
}

AnyArray LeadWithItems(const AnyArray& array, const ReducedItems& items)
{
    if (!items.axis)
        return array;

    std::vector<int32_t> axes = {*items.axis};
    for (int32_t axis = 0; axis < static_cast<int32_t>(array.GetShape().size()); ++axis)
    {
        if (axis != *items.axis)
            axes.push_back(axis);
    }
    return array.Transpose(axes);
}

AnyArray BroadcastReduced(const AnyArray& reduced, const std::vector<int32_t>& shape)
{
    std::vector<int32_t> strides(shape.size(), 0);
    const bool keeps_axes = reduced.GetShape().size() == shape.size();
    for (size_t axis = 0; keeps_axes && axis < shape.size(); ++axis)
    {
        const bool is_reduced = reduced.GetShape()[axis] != shape[axis];
        strides[axis] = is_reduced ? 0 : reduced.GetStrides()[axis];
    }
    return AnyArray(reduced.GetBuffer(), reduced.GetDtype(), shape, strides, reduced.GetOffset());
}

GradientFlow DescribeFlow(
    const AnyArray& values,
    const AnyArray& out,
    const CountedItems& items,
    const Stream& stream
)
{
    const AnyArray source = BroadcastReduced(*out.GetGrad(), values.GetShape());
    GradientFlow flow = {
        LeadWithItems(*values.GetGrad(), items.reduced),
        LeadWithItems(source, items.reduced),
        items.reduced.count
    };
    if (items.reduced.axis)
    {
        const size_t extent = static_cast<size_t>(values.GetShape()[*items.reduced.axis]);
        flow.elements_per_item = static_cast<int32_t>(values.GetSize() / extent);
        flow.element_count = items.reduced.count * flow.elements_per_item;
    }
    if (items.device_count)
        flow.item_count = Clone(items.device_count->Detach(), stream);
    return flow;
}

bool PassesGradient(const AnyArray& values, const AnyArray& out)
{
    return IsTapeActive() && values.RequiresGrad() && out.RequiresGrad();
}

void RecordSum(
    const AnyArray& values,
    const AnyArray& out,
    const CountedItems& items,
    const Stream& stream
)
{
    if (!PassesGradient(values, out))
        return;

    const GradientFlow flow = DescribeFlow(values, out, items, stream);
    RecordStep({stream, {*values.GetGrad()}, [flow](const Stream& backward_stream) {
                    AddGradient(flow, backward_stream);
                }});
}

std::vector<OverwriteCheck> WatchFactors(const AnyArray& factors, const Stream& stream)
{
    if (!ChecksOverwrites())
        return {};
    return {OverwriteCheck(factors, "an array given to ArrayInner", stream)};
}

void RecordProduct(
    const AnyArray& values,
    const AnyArray& factors,
    const AnyArray& out,
    const CountedItems& items,
    const Stream& stream
)
{
    if (!PassesGradient(values, out))
        return;

    const GradientFlow flow = DescribeFlow(values, out, items, stream);
    const AnyArray scales = LeadWithItems(factors, items.reduced);
    const std::vector<OverwriteCheck> checks = WatchFactors(factors, stream);
    const auto play_backward = [flow, scales, checks](const Stream& backward_stream) {
        for (const OverwriteCheck& check : checks)
            check.CompareEveryElement(backward_stream);
        AddScaledGradient(flow, scales, backward_stream);
    };
    RecordStep({stream, {*values.GetGrad()}, play_backward, checks});
}

void RequireSummableElements(const DataType& dtype)
{
    const bool is_summable =
        dtype.kind != ElementKind::Struct && FindKeyKind(DataType{dtype.scalar_type}).has_value();
    if (!is_summable)
        throw ArgumentError(
            "Reductions take 32 or 64 bit integers or floats, not {}", dtype.GetName()
        );
}

void RequireMatchingOperands(const AnyArray& a, const AnyArray& b)
{
    RequireSameDevice(a.GetDevice(), b.GetDevice());
    if (b.GetDtype() != a.GetDtype() || b.GetShape() != a.GetShape())
        throw ArgumentError("Inner products need two arrays of the same dtype and shape");
}

template <typename T>
LaneLayout DescribePartials(const LaneSums& sums)
{
    constexpr int32_t item_size = sizeof(T);
    constexpr int32_t lane_axis = reduction_outer_dimension_count - 1;

    LaneLayout layout = DescribeSingleLane(sums.address);
    layout.outer_shape[lane_axis] = sums.lane_count;
    layout.outer_strides[lane_axis] = sums.tiles_per_lane * item_size;
    layout.item_count = sums.tiles_per_lane;
    layout.item_stride = item_size;
    return layout;
}

template <typename T, typename Kernels>
auto SumPartials(const Kernels& kernels, const Stream& stream)
{
    return [&kernels, &stream](const LaneSums& partials, const LaneSums& sums) {
        const LaneLayout values = DescribePartials<T>(partials);
        const ItemLimit items =
            LimitItems(std::nullopt, static_cast<size_t>(values.item_count), stream);
        LaunchLanes(kernels.sum, {values, items, sums}, sums, stream);
    };
}

template <typename T, typename Kernels>
void SumLanes(
    const Kernels& kernels,
    const Reduction& reduction,
    const ItemLimit& items,
    uint64_t target,
    const Stream& stream
)
{
    const LaneLayout values = DescribeLanes(reduction);
    if (stream.GetDevice().GetBackendKind() == BackendKind::Cpu)
    {
        const auto sum = [=](CpuPool& pool) {
            LaneLayout counted = values;
            counted.item_count = ReadItemCount(items);
            SumOnPool<T>(pool, counted, target);
        };
        LaunchOnCpu("SumOnPool", sum, stream);
        return;
    }

    const int32_t lane_count = CountOuter(values) * values.component_count;

    const auto launch_first_pass = [&](const LaneSums& sums) {
        LaunchLanes(kernels.sum, {values, items, sums}, sums, stream);
    };
    ReduceLanes<T>(
        lane_count,
        reduction.count,
        target,
        launch_first_pass,
        SumPartials<T>(kernels, stream),
        stream
    );
}

template <typename T, typename Kernels>
void MultiplyLanes(
    const Kernels& kernels,
    const Reduction& a,
    const Reduction& b,
    const ItemLimit& items,
    uint64_t target,
    const Stream& stream
)
{
    const LaneLayout a_lanes = DescribeLanes(a);
    const LaneLayout b_lanes = DescribeLanes(b);
    if (stream.GetDevice().GetBackendKind() == BackendKind::Cpu)
    {
        const auto multiply = [=](CpuPool& pool) {
            LaneLayout counted = a_lanes;
            counted.item_count = ReadItemCount(items);
            MultiplyOnPool<T>(pool, counted, b_lanes, target);
        };
        LaunchOnCpu("MultiplyOnPool", multiply, stream);
        return;
    }

    const auto launch_first_pass = [&](const LaneSums& sums) {
        LaunchLanes(kernels.multiply, {a_lanes, b_lanes, items, sums}, sums, stream);
    };
    ReduceLanes<T>(
        CountOuter(a_lanes),
        a.count,
        target,
        launch_first_pass,
        SumPartials<T>(kernels, stream),
        stream
    );
}

template <typename Run>
void DispatchScalar(ScalarType scalar_type, const Run& run)
{
    switch (scalar_type)
    {
    case ScalarType::Int32:
    case ScalarType::UInt32:
        run(uint32_t{}, ReductionKernels{SumUintLanes, MultiplyUintLanes});
        return;
    case ScalarType::Int64:
    case ScalarType::UInt64:
        run(uint64_t{}, ReductionKernels{SumUint64Lanes, MultiplyUint64Lanes});
        return;
    case ScalarType::Float32:
        run(float{}, ReductionKernels{SumFloatLanes, MultiplyFloatLanes});
        return;
    default:
        run(double{}, ReductionKernels{SumDoubleLanes, MultiplyDoubleLanes});
        return;
    }
}

}  // namespace

void ArraySum(
    const AnyArray& values,
    const AnyArray& out,
    const Stream& stream,
    const std::optional<ItemCount>& value_count,
    std::optional<int32_t> axis
)
{
    const DataType& dtype = values.GetDtype();
    RequireSameDevice(stream.GetDevice(), values.GetDevice());
    RequireSameDevice(stream.GetDevice(), out.GetDevice());
    RequireSummableElements(dtype);
    RequireOutput(out, dtype, DescribeReducedShape(values, axis));

    const CountedItems items = CountReducedItems(values, value_count, axis, stream);
    RecordOverwrite({out, 0, out.GetSize()}, stream);
    if (items.reduced.count == 0)
    {
        out.Detach().Zero(stream);
        return;
    }
    if (out.GetSize() == 0)
        return;

    RecordSum(values, out, items, stream);
    const Reduction reduction = DescribeReduction(values, items.reduced, stream);
    const StagedOutput output(out.Detach());
    DispatchScalar(dtype.scalar_type, [&](auto scalar, const auto& kernels) {
        SumLanes<decltype(scalar)>(kernels, reduction, items.limit, output.GetTarget(), stream);
    });
    output.Finish(stream);
}

AnyArray ArraySum(
    const AnyArray& values,
    const Stream& stream,
    const std::optional<ItemCount>& value_count,
    std::optional<int32_t> axis
)
{
    const AnyArray empty =
        Empty(DescribeReducedShape(values, axis), values.GetDtype(), values.GetDevice());
    const AnyArray out = values.RequiresGrad() ? empty.WithGrad(stream) : empty;
    ArraySum(values, out, stream, value_count, axis);
    return out;
}

void ArrayInner(
    const AnyArray& a,
    const AnyArray& b,
    const AnyArray& out,
    const Stream& stream,
    const std::optional<ItemCount>& count,
    std::optional<int32_t> axis
)
{
    const DataType& dtype = a.GetDtype();
    RequireSameDevice(stream.GetDevice(), a.GetDevice());
    RequireSameDevice(stream.GetDevice(), out.GetDevice());
    RequireMatchingOperands(a, b);
    RequireSummableElements(dtype);
    RequireOutput(out, DataType{dtype.scalar_type}, DescribeReducedShape(a, axis));

    const CountedItems items = CountReducedItems(a, count, axis, stream);
    RecordOverwrite({out, 0, out.GetSize()}, stream);
    if (items.reduced.count == 0)
    {
        out.Detach().Zero(stream);
        return;
    }
    if (out.GetSize() == 0)
        return;

    RecordProduct(a, b, out, items, stream);
    RecordProduct(b, a, out, items, stream);
    const Reduction a_reduction = DescribeReduction(a, items.reduced, stream);
    const Reduction b_reduction = DescribeReduction(b, items.reduced, stream);
    const StagedOutput output(out.Detach());
    DispatchScalar(dtype.scalar_type, [&](auto scalar, const auto& kernels) {
        MultiplyLanes<decltype(scalar)>(
            kernels, a_reduction, b_reduction, items.limit, output.GetTarget(), stream
        );
    });
    output.Finish(stream);
}

AnyArray ArrayInner(
    const AnyArray& a,
    const AnyArray& b,
    const Stream& stream,
    const std::optional<ItemCount>& count,
    std::optional<int32_t> axis
)
{
    const DataType scalar = {a.GetDtype().scalar_type};
    const AnyArray empty = Empty(DescribeReducedShape(a, axis), scalar, a.GetDevice());
    const bool needs_gradient = a.RequiresGrad() || b.RequiresGrad();
    const AnyArray out = needs_gradient ? empty.WithGrad(stream) : empty;
    ArrayInner(a, b, out, stream, count, axis);
    return out;
}

}  // namespace chrono_compute::utils

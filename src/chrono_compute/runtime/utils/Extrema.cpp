// SPDX-License-Identifier: BSD-3-Clause

#include "chrono_compute/runtime/utils/Extrema.h"

#include <cstdint>

#include "Extrema_kernels.h"
#include "chrono_compute/runtime/array/Array.h"
#include "chrono_compute/runtime/array/tape/TapeRecording.h"
#include "chrono_compute/runtime/core/Error.h"
#include "chrono_compute/runtime/device/Stream.h"
#include "chrono_compute/runtime/device/TypedKernel.h"
#include "chrono_compute/runtime/utils/LimitItems.h"
#include "chrono_compute/runtime/utils/Reduction.h"
#include "chrono_compute/runtime/utils/SortKeys.h"
#include "chrono_compute/runtime/utils/kernels/ExtremeFormat.h"

namespace chrono_compute::utils {

namespace {

enum class Extreme { Smallest, Largest };

struct ExtremeSearch {
    const AnyArray& values;
    const std::optional<ItemCount>& count;
    std::optional<int32_t> axis;
    Extreme extreme;
};

ExtremeFormat DescribeFormat(const DataType& dtype, Extreme extreme)
{
    const DataType scalar = {dtype.scalar_type};
    const std::optional<SortKeyKind> key_kind = FindKeyKind(scalar);
    if (dtype.kind == ElementKind::Struct || !key_kind)
        throw ArgumentError(
            "Minimums and maximums take 32 or 64 bit integers or floats, not {}", dtype.GetName()
        );

    constexpr int32_t bits_per_byte = 8;
    const int32_t bit_count = static_cast<int32_t>(scalar.GetSize()) * bits_per_byte;
    return {*key_kind, bit_count, extreme == Extreme::Largest ? 1 : 0};
}

Array<ExtremeCandidate> FindCandidates(
    const ExtremeSearch& search,
    const ExtremeFormat& format,
    const Stream& stream
)
{
    const ReducedItems extent = ResolveItems(search.values, search.axis);
    const ItemLimit items = LimitItems(search.count, static_cast<size_t>(extent.count), stream);
    const LaneLayout values =
        DescribeLanes(DescribeReduction(search.values, {extent.axis, items.capacity}, stream));

    const int32_t lane_count = CountOuter(values) * values.component_count;
    const Array<ExtremeCandidate> candidates =
        Empty<ExtremeCandidate>({lane_count}, stream.GetDevice());
    const auto find_first = [&](const LaneSums& chosen) {
        LaunchLanes(FindTileExtremes, {values, items, format, chosen}, chosen, stream);
    };
    const auto merge = [&](const LaneSums& partials, const LaneSums& chosen) {
        LaunchLanes(MergeTileExtremes, {partials, chosen}, chosen, stream);
    };
    ReduceLanes<ExtremeCandidate>(
        lane_count, items.capacity, candidates.GetPtr().address, find_first, merge, stream
    );
    return candidates;
}

void RequireSearchable(
    const ExtremeSearch& search,
    const AnyArray& out,
    const DataType& out_dtype,
    const Stream& stream
)
{
    RequireSameDevice(stream.GetDevice(), search.values.GetDevice());
    RequireSameDevice(stream.GetDevice(), out.GetDevice());
    RefuseGradients("minimums and maximums", {search.values, out});
    RequireOutput(out, out_dtype, DescribeReducedShape(search.values, search.axis));
}

void FindExtremeValues(const ExtremeSearch& search, const AnyArray& out, const Stream& stream)
{
    const DataType& dtype = search.values.GetDtype();
    const ExtremeFormat format = DescribeFormat(dtype, search.extreme);
    RequireSearchable(search, out, dtype, stream);
    if (out.GetSize() == 0)
        return;

    const Array<ExtremeCandidate> candidates = FindCandidates(search, format, stream);
    const int32_t lane_count = static_cast<int32_t>(candidates.GetSize());
    const int32_t thread_count = LimitThreadCount(WriteExtremeValues.code, lane_count);
    const StagedOutput output(out);
    Launch(
        WriteExtremeValues,
        thread_count,
        {{candidates.GetPtr()}, output.GetTarget(), format, lane_count, thread_count},
        stream
    );
    output.Finish(stream);
}

void FindExtremeItems(const ExtremeSearch& search, const AnyArray& out, const Stream& stream)
{
    const DataType& dtype = search.values.GetDtype();
    const ExtremeFormat format = DescribeFormat(dtype, search.extreme);
    if (dtype.kind != ElementKind::Scalar)
        throw ArgumentError("Finding an extreme item takes scalars, not {}", dtype.GetName());
    RequireSearchable(search, out, dtype_for<int32_t>, stream);
    if (out.GetSize() == 0)
        return;

    const Array<ExtremeCandidate> candidates = FindCandidates(search, format, stream);
    const int32_t lane_count = static_cast<int32_t>(candidates.GetSize());
    const int32_t thread_count = LimitThreadCount(WriteExtremeItems.code, lane_count);
    const StagedOutput output(out);
    Launch(
        WriteExtremeItems,
        thread_count,
        {{candidates.GetPtr()}, {output.GetTarget()}, lane_count, thread_count},
        stream
    );
    output.Finish(stream);
}

}  // namespace

void ArrayMin(
    const AnyArray& values,
    const AnyArray& out,
    const Stream& stream,
    const std::optional<ItemCount>& value_count,
    std::optional<int32_t> axis
)
{
    FindExtremeValues({values, value_count, axis, Extreme::Smallest}, out, stream);
}

AnyArray ArrayMin(
    const AnyArray& values,
    const Stream& stream,
    const std::optional<ItemCount>& value_count,
    std::optional<int32_t> axis
)
{
    const AnyArray out =
        Empty(DescribeReducedShape(values, axis), values.GetDtype(), values.GetDevice());
    ArrayMin(values, out, stream, value_count, axis);
    return out;
}

void ArrayMax(
    const AnyArray& values,
    const AnyArray& out,
    const Stream& stream,
    const std::optional<ItemCount>& value_count,
    std::optional<int32_t> axis
)
{
    FindExtremeValues({values, value_count, axis, Extreme::Largest}, out, stream);
}

AnyArray ArrayMax(
    const AnyArray& values,
    const Stream& stream,
    const std::optional<ItemCount>& value_count,
    std::optional<int32_t> axis
)
{
    const AnyArray out =
        Empty(DescribeReducedShape(values, axis), values.GetDtype(), values.GetDevice());
    ArrayMax(values, out, stream, value_count, axis);
    return out;
}

void ArrayArgMin(
    const AnyArray& values,
    const AnyArray& out,
    const Stream& stream,
    const std::optional<ItemCount>& value_count,
    std::optional<int32_t> axis
)
{
    FindExtremeItems({values, value_count, axis, Extreme::Smallest}, out, stream);
}

AnyArray ArrayArgMin(
    const AnyArray& values,
    const Stream& stream,
    const std::optional<ItemCount>& value_count,
    std::optional<int32_t> axis
)
{
    const AnyArray out =
        Empty(DescribeReducedShape(values, axis), dtype_for<int32_t>, values.GetDevice());
    ArrayArgMin(values, out, stream, value_count, axis);
    return out;
}

void ArrayArgMax(
    const AnyArray& values,
    const AnyArray& out,
    const Stream& stream,
    const std::optional<ItemCount>& value_count,
    std::optional<int32_t> axis
)
{
    FindExtremeItems({values, value_count, axis, Extreme::Largest}, out, stream);
}

AnyArray ArrayArgMax(
    const AnyArray& values,
    const Stream& stream,
    const std::optional<ItemCount>& value_count,
    std::optional<int32_t> axis
)
{
    const AnyArray out =
        Empty(DescribeReducedShape(values, axis), dtype_for<int32_t>, values.GetDevice());
    ArrayArgMax(values, out, stream, value_count, axis);
    return out;
}

}  // namespace chrono_compute::utils

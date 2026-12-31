// SPDX-License-Identifier: BSD-3-Clause

#include "chrono_compute/runtime/utils/Scatter.h"

#include <algorithm>
#include <array>
#include <cstddef>
#include <limits>

#include "Scatter_kernels.h"
#include "chrono_compute/runtime/array/Array.h"
#include "chrono_compute/runtime/array/tape/TapeRecording.h"
#include "chrono_compute/runtime/core/Error.h"
#include "chrono_compute/runtime/device/Stream.h"
#include "chrono_compute/runtime/device/TypedKernel.h"
#include "chrono_compute/runtime/utils/ItemView.h"
#include "chrono_compute/runtime/utils/ScatterRecords.h"
#include "chrono_compute/runtime/utils/Sort.h"

namespace chrono_compute::utils {

namespace {

template <typename Gather, typename Fold, typename Add>
struct ScatterKernels {
    TypedKernel<Gather> gather;
    TypedKernel<Fold> fold;
    TypedKernel<Add> add;
};

template <typename Gather, typename Fold, typename Add>
ScatterKernels(TypedKernel<Gather>, TypedKernel<Fold>, TypedKernel<Add>)
    -> ScatterKernels<Gather, Fold, Add>;

template <typename Fold>
void SumRuns(const TypedKernel<Fold>& fold, const ScatterRuns& runs, const Stream& stream)
{
    const LaunchSize threads = runs.thread_count;
    Launch(MeasureRunOffsets, threads, {runs}, stream);
    for (int64_t stride = 1; stride < runs.item_count; stride *= scatter_fold_size)
        Launch(fold, threads, {runs, static_cast<int32_t>(stride)}, stream);
}

template <typename T, typename Add>
void AddItems(
    const TypedKernel<Add>& add,
    const AnyArray& values,
    const AnyArray& indices,
    const AnyArray& out,
    const Stream& stream
)
{
    const int32_t thread_count = LimitThreadCount(add.code, static_cast<int32_t>(values.GetSize()));
    Launch(
        add,
        thread_count,
        {ViewItems<T>(values),
         ViewItems<int32_t>(indices),
         ViewItems<T>(out),
         values.GetDtype().GetComponentCount(),
         thread_count},
        stream
    );
}

template <typename T, typename Kernels>
void AddSortedItems(
    const Kernels& kernels,
    const AnyArray& values,
    const AnyArray& indices,
    const AnyArray& out,
    const Stream& stream
)
{
    const Device& device = stream.GetDevice();
    const int32_t count = static_cast<int32_t>(values.GetSize());
    const int32_t target_count = static_cast<int32_t>(out.GetSize());
    const int32_t component_count = values.GetDtype().GetComponentCount();
    const int32_t thread_count = LimitThreadCount(MeasureRunOffsets.code, count);
    const LaunchSize threads = thread_count;

    const Array<uint64_t> keys = Empty<uint64_t>({2 * count}, device);
    const Array<int32_t> order = Empty<int32_t>({2 * count}, device);
    Launch(
        WriteScatterKeys,
        threads,
        {ViewItems<int32_t>(indices),
         target_count,
         {keys.GetPtr()},
         {order.GetPtr()},
         thread_count},
        stream
    );
    RadixSortPairs(keys, order, count, stream, 0, CountBits(static_cast<uint32_t>(target_count)));

    const Array<int32_t> run_offsets = Empty<int32_t>({count}, device);
    const Array<T, 2> sums = Empty<T, 2>({count, component_count}, device);
    const ScatterRuns runs = {
        {keys.GetPtr()},
        {run_offsets.GetPtr()},
        sums.GetPtr().address,
        count,
        component_count,
        thread_count,
        0
    };
    Launch(kernels.gather, threads, {runs, ViewItems<T>(values), {order.GetPtr()}}, stream);
    SumRuns(kernels.fold, runs, stream);
    Launch(kernels.add, threads, {runs, ViewItems<T>(out)}, stream);
}

void RequireScatterArrays(
    const AnyArray& values,
    const AnyArray& indices,
    const AnyArray& out,
    const Stream& stream
)
{
    for (const AnyArray* array : {&values, &indices, &out})
        RequireSameDevice(stream.GetDevice(), array->GetDevice());
    RefuseGradients("scatters", {values, out});

    const DataType& dtype = values.GetDtype();
    const bool has_float_components =
        dtype.kind != ElementKind::Struct &&
        (dtype.scalar_type == ScalarType::Float32 || dtype.scalar_type == ScalarType::Float64);
    if (!has_float_components)
        throw ArgumentError(
            "ScatterAdd takes 32 or 64 bit floats or vectors of them, not {}", dtype.GetName()
        );
    if (out.GetDtype() != dtype)
        throw ArgumentError(
            "ScatterAdd adds {} values to an array of the same dtype, not {}",
            dtype.GetName(),
            out.GetDtype().GetName()
        );
    if (indices.GetDtype() != dtype_for<int32_t> || indices.GetSize() != values.GetSize())
        throw ArgumentError(
            "ScatterAdd needs one int32 index for each of its {} values, not {} of {}",
            values.GetSize(),
            indices.GetSize(),
            indices.GetDtype().GetName()
        );

    constexpr size_t largest_count = std::numeric_limits<int32_t>::max() / 2;
    if (values.GetSize() > largest_count)
        throw ArgumentError(
            "ScatterAdd takes at most {} values, not {}", largest_count, values.GetSize()
        );
}

int32_t MultiplyCapacity(const ScatterCapacity& capacity)
{
    constexpr int64_t largest_capacity = std::numeric_limits<int32_t>::max() / 2;
    const int64_t records = int64_t{capacity.thread_count} * capacity.records_per_thread;
    if (records > largest_capacity)
        throw ArgumentError(
            "A deterministic launch of {} threads with {} records each needs more than the {} "
            "records one launch can hold",
            capacity.thread_count,
            capacity.records_per_thread,
            largest_capacity
        );
    return static_cast<int32_t>(records);
}

template <typename T, typename Kernels>
void AddRecords(
    const Kernels& kernels,
    const Array<uint64_t>& targets,
    const Array<uint64_t>& value_keys,
    int32_t count,
    const Stream& stream
)
{
    const Array<int32_t> run_offsets = Empty<int32_t>({count}, stream.GetDevice());
    const Array<T> sums = Empty<T>({count}, stream.GetDevice());
    const int32_t thread_count = LimitThreadCount(MeasureRunOffsets.code, count);
    const ScatterRuns runs = {
        {targets.GetPtr()}, {run_offsets.GetPtr()}, sums.GetPtr().address, count, 1, thread_count, 0
    };

    Launch(kernels.gather, thread_count, {runs, {value_keys.GetPtr()}}, stream);
    SumRuns(kernels.fold, runs, stream);
    Launch(kernels.add, thread_count, {runs}, stream);
}

}  // namespace

void ScatterAdd(
    const AnyArray& values,
    const AnyArray& indices,
    const AnyArray& out,
    const Stream& stream
)
{
    RequireScatterArrays(values, indices, out, stream);
    if (values.GetSize() == 0 || out.GetSize() == 0)
        return;

    const bool is_float = values.GetDtype().scalar_type == ScalarType::Float32;
    const bool is_deterministic =
        stream.GetDevice().GetConfig().determinism == Determinism::RunToRun;
    if (is_deterministic && is_float)
        AddSortedItems<float>(
            ScatterKernels{GatherFloatItems, FoldFloatRuns, AddFloatRuns},
            values,
            indices,
            out,
            stream
        );
    else if (is_deterministic)
        AddSortedItems<double>(
            ScatterKernels{GatherDoubleItems, FoldDoubleRuns, AddDoubleRuns},
            values,
            indices,
            out,
            stream
        );
    else if (is_float)
        AddItems<float>(AddFloatItems, values, indices, out, stream);
    else
        AddItems<double>(AddDoubleItems, values, indices, out, stream);
}

ScatterRecords::ScatterRecords(const ScatterCapacity& capacity, const Stream& stream)
    : m_capacity(MultiplyCapacity(capacity)),
      m_targets(Empty<uint64_t>({m_capacity}, stream.GetDevice())),
      m_values(Empty<uint64_t>({m_capacity}, stream.GetDevice())),
      m_previous(Empty<int32_t>({m_capacity}, stream.GetDevice())),
      m_log(stream.GetDevice(), sizeof(ScatterLog))
{
    ScatterLog opened = {};
    opened.targets = {m_targets.GetPtr()};
    opened.values = {m_values.GetPtr()};
    opened.previous = {m_previous.GetPtr()};
    opened.capacity = m_capacity;
    opened.thread_count = capacity.thread_count;
    Launch(OpenScatterLog, {1, 1, 1}, {{m_log.GetAddress()}, opened}, stream);
}

uint64_t ScatterRecords::GetLogAddress() const
{
    return m_log.GetAddress();
}

void ScatterRecords::AddToTargets(ScatterPrecision precision, const Stream& stream) const
{
    const int32_t count = CountRecords(stream);
    if (count == 0)
        return;

    const Array<uint64_t> targets = Empty<uint64_t>({2 * count}, stream.GetDevice());
    const Array<uint64_t> value_keys = Empty<uint64_t>({2 * count}, stream.GetDevice());
    const int32_t thread_count = LimitThreadCount(ListLogRecords.code, count);
    Launch(
        ListLogRecords,
        thread_count,
        {{m_log.GetAddress()}, {targets.GetPtr()}, {value_keys.GetPtr()}, count, thread_count},
        stream
    );

    constexpr int32_t first_float_bit = 32;
    const int32_t first_value_bit = precision == ScatterPrecision::Double ? 0 : first_float_bit;
    RadixSortPairs(value_keys, targets, count, stream, first_value_bit);
    const BitRange target_bits = FindTargetBits(stream);
    RadixSortPairs(targets, value_keys, count, stream, target_bits.begin, target_bits.end);

    if (precision == ScatterPrecision::Double)
        AddRecords<double>(
            ScatterKernels{UnpackDoubleRecords, FoldDoubleRuns, AddDoubleRecords},
            targets,
            value_keys,
            count,
            stream
        );
    else
        AddRecords<float>(
            ScatterKernels{UnpackFloatRecords, FoldFloatRuns, AddFloatRecords},
            targets,
            value_keys,
            count,
            stream
        );
}

int32_t ScatterRecords::CountRecords(const Stream& stream) const
{
    if (stream.IsCapturing())
        return m_capacity;

    uint32_t recorded = 0;
    m_log.Read(offsetof(ScatterLog, record_count), &recorded, sizeof(recorded), stream);
    return static_cast<int32_t>(std::min(recorded, static_cast<uint32_t>(m_capacity)));
}

BitRange ScatterRecords::FindTargetBits(const Stream& stream) const
{
    constexpr int32_t address_bits = 48;
    if (stream.IsCapturing())
        return {0, address_bits};

    uint64_t varying = 0;
    m_log.Read(offsetof(ScatterLog, varying_target_bits), &varying, sizeof(varying), stream);
    BitRange bits = {0, address_bits};
    while (bits.begin < bits.end && ((varying >> bits.begin) & 1) == 0)
        ++bits.begin;
    while (bits.begin < bits.end && ((varying >> (bits.end - 1)) & 1) == 0)
        --bits.end;
    return bits;
}

}  // namespace chrono_compute::utils

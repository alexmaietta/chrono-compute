// SPDX-License-Identifier: BSD-3-Clause

#include "chrono_compute/runtime/utils/ReduceByKey.h"

#include <array>

#include "ReduceByKey_kernels.h"
#include "chrono_compute/runtime/array/Array.h"
#include "chrono_compute/runtime/array/tape/TapeRecording.h"
#include "chrono_compute/runtime/core/Error.h"
#include "chrono_compute/runtime/device/Stream.h"
#include "chrono_compute/runtime/device/TypedKernel.h"
#include "chrono_compute/runtime/utils/ItemView.h"
#include "chrono_compute/runtime/utils/LimitItems.h"
#include "chrono_compute/runtime/utils/RunLength.h"
#include "chrono_compute/runtime/utils/Scan.h"
#include "chrono_compute/runtime/utils/SortKeys.h"
#include "chrono_compute/runtime/utils/kernels/ExtremeFormat.h"

namespace chrono_compute::utils {

namespace {

ExtremeFormat DescribeFormat(const DataType& dtype, ReduceOperation operation)
{
    const DataType scalar = {dtype.scalar_type};
    const std::optional<SortKeyKind> key_kind = FindKeyKind(scalar);
    if (dtype.kind == ElementKind::Struct || !key_kind)
        throw ArgumentError(
            "Reducing by key takes values of 32 or 64 bit integers or floats, not {}",
            dtype.GetName()
        );

    constexpr int32_t bits_per_byte = 8;
    const int32_t bit_count = static_cast<int32_t>(scalar.GetSize()) * bits_per_byte;
    return {*key_kind, bit_count, operation == ReduceOperation::Max ? 1 : 0};
}

void RequireKeyedArrays(const KeyedArrays& items, const KeyedArrays& reduced, const Stream& stream)
{
    RequireSameDevice(stream.GetDevice(), items.values.GetDevice());
    RequireSameDevice(stream.GetDevice(), reduced.values.GetDevice());
    RefuseGradients("reductions by key", {items.values, reduced.values});

    if (items.keys.GetSize() != items.values.GetSize())
        throw ArgumentError(
            "Reducing by key needs one key for each of its {} values, not {}",
            items.values.GetSize(),
            items.keys.GetSize()
        );

    const bool fits = reduced.values.GetDtype() == items.values.GetDtype() &&
                      reduced.values.GetSize() >= reduced.keys.GetSize();
    if (!fits)
        throw ArgumentError(
            "Reduced values need the dtype {} and one element for each reduced key",
            items.values.GetDtype().GetName()
        );
}

template <typename Parameters>
void FoldRuns(
    const TypedKernel<Parameters>& fold,
    const KeyedRuns& runs,
    const Array<int32_t>& run_indices,
    const ItemLimit& items,
    const Stream& stream
)
{
    const int32_t thread_count = LimitThreadCount(fold.code, runs.capacity);
    const LaunchSize threads = thread_count;
    for (int64_t stride = 1; stride < runs.capacity; stride *= keyed_fold_size)
        Launch(
            fold,
            threads,
            {runs, {run_indices.GetPtr()}, items, static_cast<int32_t>(stride), thread_count},
            stream
        );
}

void FoldPartials(
    const KeyedRuns& runs,
    const Array<int32_t>& run_indices,
    const ItemLimit& items,
    const DataType& dtype,
    ReduceOperation operation,
    const Stream& stream
)
{
    if (operation != ReduceOperation::Add)
        FoldRuns(FoldKeyedExtremes, runs, run_indices, items, stream);
    else if (dtype.scalar_type == ScalarType::Float32)
        FoldRuns(FoldKeyedFloats, runs, run_indices, items, stream);
    else if (dtype.scalar_type == ScalarType::Float64)
        FoldRuns(FoldKeyedDoubles, runs, run_indices, items, stream);
    else
        FoldRuns(FoldKeyedIntegers, runs, run_indices, items, stream);
}

}  // namespace

void ReduceByKey(
    const KeyedArrays& items,
    const KeyedArrays& reduced,
    const AnyArray& reduced_count,
    const Stream& stream,
    ReduceOperation operation,
    const std::optional<ItemCount>& item_count
)
{
    RequireKeyedArrays(items, reduced, stream);
    const DataType& dtype = items.values.GetDtype();
    const ExtremeFormat format = DescribeFormat(dtype, operation);
    const ItemLimit limit = LimitItems(item_count, items.values.GetSize(), stream);

    const Device& device = stream.GetDevice();
    const int32_t capacity = limit.capacity;
    const Array<int32_t> lengths = Empty<int32_t>({capacity}, device);
    RunlengthEncode(items.keys, reduced.keys, lengths, reduced_count, stream, item_count);
    if (capacity == 0)
        return;

    const Array<int32_t> starts = Empty<int32_t>({capacity}, device);
    const Array<int32_t> run_indices = Zeros<int32_t>({capacity}, stream);
    const Array<uint64_t, 2> partials =
        Empty<uint64_t, 2>({capacity, dtype.GetComponentCount()}, device);
    const KeyedRuns runs = {
        {starts.GetPtr()},
        {lengths.GetPtr()},
        {reduced_count.GetPtr()},
        partials.GetPtr().address,
        capacity,
        dtype.GetComponentCount()
    };
    const int32_t thread_count = LimitThreadCount(ClearLaterLengths.code, capacity);
    const LaunchSize threads = thread_count;

    Launch(ClearLaterLengths, threads, {runs, thread_count}, stream);
    ArrayScan(lengths, starts, stream, ScanKind::Exclusive);
    Launch(MarkRunHeads, threads, {runs, {run_indices.GetPtr()}, thread_count}, stream);
    ArrayScan(run_indices, run_indices, stream);

    const bool folds_keys = operation != ReduceOperation::Add;
    Launch(
        LoadPartials,
        threads,
        {runs, ViewItems<uint32_t>(items.values), limit, format, folds_keys ? 1 : 0, thread_count},
        stream
    );
    FoldPartials(runs, run_indices, limit, dtype, operation, stream);
    Launch(
        StoreReduced,
        threads,
        {runs, ViewItems<uint32_t>(reduced.values), format, folds_keys ? 1 : 0, thread_count},
        stream
    );
}

int32_t ReduceByKey(
    const KeyedArrays& items,
    const KeyedArrays& reduced,
    const Stream& stream,
    ReduceOperation operation,
    const std::optional<ItemCount>& item_count
)
{
    const Array<int32_t> reduced_count = Empty<int32_t>({1}, stream.GetDevice());
    ReduceByKey(items, reduced, reduced_count, stream, operation, item_count);
    return reduced_count.ReadItem(stream);
}

}  // namespace chrono_compute::utils

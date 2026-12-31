// SPDX-License-Identifier: BSD-3-Clause

#include "chrono_compute/runtime/utils/RunLength.h"

#include <array>

#include "RunLength_kernels.h"
#include "chrono_compute/runtime/array/Array.h"
#include "chrono_compute/runtime/core/Error.h"
#include "chrono_compute/runtime/device/Stream.h"
#include "chrono_compute/runtime/device/TypedKernel.h"
#include "chrono_compute/runtime/utils/ItemView.h"
#include "chrono_compute/runtime/utils/LimitItems.h"
#include "chrono_compute/runtime/utils/Scan.h"

namespace chrono_compute::utils {

namespace {

template <typename MarkParameters, typename WriteParameters>
struct RunKernels {
    TypedKernel<MarkParameters> mark;
    TypedKernel<WriteParameters> write;
};

struct RunOutputs {
    const AnyArray& values;
    const AnyArray& lengths;
    const AnyArray& count;
};

bool IsRunValue(const DataType& dtype)
{
    return dtype == dtype_for<int32_t> || dtype == dtype_for<uint32_t> ||
           dtype == dtype_for<int64_t> || dtype == dtype_for<uint64_t>;
}

void RequireRunArrays(const AnyArray& values, const RunOutputs& runs, int32_t value_count)
{
    const DataType& dtype = values.GetDtype();
    if (!IsRunValue(dtype))
        throw ArgumentError(
            "Run-length encoding takes 32 or 64 bit integers, not {}", dtype.GetName()
        );
    if (runs.values.GetDtype() != dtype)
        throw ArgumentError(
            "Run values need the dtype of the values, {}, not {}",
            dtype.GetName(),
            runs.values.GetDtype().GetName()
        );

    const bool has_int_counts = runs.lengths.GetDtype() == dtype_for<int32_t> &&
                                runs.count.GetDtype() == dtype_for<int32_t>;
    if (!has_int_counts || runs.count.GetSize() == 0)
        throw ArgumentError("Run lengths and the run count are int32 arrays");

    const size_t count = static_cast<size_t>(value_count);
    const bool fits = value_count >= 0 && count <= values.GetSize() &&
                      count <= runs.values.GetSize() && count <= runs.lengths.GetSize();
    if (!fits)
        throw ArgumentError(
            "Encoding {} of {} values needs run arrays of at least as many elements",
            value_count,
            values.GetSize()
        );
}

template <typename T, typename Kernels>
void EncodeRuns(
    const Kernels& kernels,
    const AnyArray& values,
    const RunOutputs& runs,
    const ItemLimit& items,
    const Stream& stream
)
{
    const ArrayView<T> source = ViewItems<T>(values);
    const ArrayView<T> run_values = ViewItems<T>(runs.values);
    const Array<int32_t> run_lengths(runs.lengths);
    const Array<int32_t> run_count(runs.count);

    const int32_t capacity = items.capacity;
    const Array<int32_t> run_indices = Empty<int32_t>({capacity}, stream.GetDevice());
    const Array<int32_t> run_ends = Empty<int32_t>({capacity}, stream.GetDevice());
    const LaunchSize threads = capacity;

    Launch(kernels.mark, threads, {source, run_indices, items}, stream);
    ArrayScan(run_indices, run_indices, stream);
    Launch(kernels.write, threads, {source, run_indices, run_values, run_ends, items}, stream);
    Launch(MeasureRuns, threads, {run_indices, run_ends, run_lengths, run_count, items}, stream);
}

}  // namespace

void RunlengthEncode(
    const AnyArray& values,
    const AnyArray& run_values,
    const AnyArray& run_lengths,
    const AnyArray& run_count,
    const Stream& stream,
    const std::optional<ItemCount>& value_count
)
{
    for (const AnyArray* array : {&values, &run_values, &run_lengths, &run_count})
        RequireSameDevice(stream.GetDevice(), array->GetDevice());

    const RunOutputs runs = {run_values, run_lengths, run_count};
    const ItemLimit items = LimitItems(value_count, values.GetSize(), stream);
    RequireRunArrays(values, runs, items.capacity);

    if (items.capacity == 0)
    {
        const int32_t no_runs = 0;
        run_count.Write(0, &no_runs, 1, stream);
        return;
    }

    const bool has_32_bit_values = values.GetDtype().GetSize() == sizeof(uint32_t);
    if (has_32_bit_values)
        EncodeRuns<uint32_t>(
            RunKernels<MarkRunStartsUintParameters, WriteRunsUintParameters>{
                MarkRunStartsUint, WriteRunsUint
            },
            values,
            runs,
            items,
            stream
        );
    else
        EncodeRuns<uint64_t>(
            RunKernels<MarkRunStartsUint64Parameters, WriteRunsUint64Parameters>{
                MarkRunStartsUint64, WriteRunsUint64
            },
            values,
            runs,
            items,
            stream
        );
}

int32_t RunlengthEncode(
    const AnyArray& values,
    const AnyArray& run_values,
    const AnyArray& run_lengths,
    const Stream& stream,
    const std::optional<ItemCount>& value_count
)
{
    const Array<int32_t> run_count = Empty<int32_t>({1}, stream.GetDevice());
    RunlengthEncode(values, run_values, run_lengths, run_count, stream, value_count);
    return run_count.ReadItem(stream);
}

void UniqueConsecutive(
    const AnyArray& values,
    const AnyArray& unique_values,
    const AnyArray& unique_count,
    const Stream& stream,
    const std::optional<ItemCount>& value_count
)
{
    const Array<int32_t> run_lengths =
        Empty<int32_t>({static_cast<int32_t>(values.GetSize())}, stream.GetDevice());
    RunlengthEncode(values, unique_values, run_lengths, unique_count, stream, value_count);
}

int32_t UniqueConsecutive(
    const AnyArray& values,
    const AnyArray& unique_values,
    const Stream& stream,
    const std::optional<ItemCount>& value_count
)
{
    const Array<int32_t> unique_count = Empty<int32_t>({1}, stream.GetDevice());
    UniqueConsecutive(values, unique_values, unique_count, stream, value_count);
    return unique_count.ReadItem(stream);
}

}  // namespace chrono_compute::utils

// SPDX-License-Identifier: BSD-3-Clause

#include "chrono_compute/runtime/types/ArrayView.h"
#include "chrono_compute/runtime/utils/kernels/ItemLimit.h"

bool StartsRun<T : IComparable>(ArrayView<T> values, int item)
{
    return item == 0 || values[item] != values[item - 1];
}

bool EndsRun<T : IComparable>(ArrayView<T> values, int item, int item_count)
{
    return item == item_count - 1 || values[item] != values[item + 1];
}

void MarkRunStarts<T : IComparable>(ArrayView<T> values,
                                    ArrayView<int> run_indices,
                                    ItemLimit items,
                                    int item)
{
    if (item < items.capacity)
        run_indices[item] = item < CountItems(items) && StartsRun(values, item) ? 1 : 0;
}

void WriteRuns<T : IComparable>(ArrayView<T> values,
                                ArrayView<int> run_indices,
                                ArrayView<T> run_values,
                                ArrayView<int> run_ends,
                                int item_count,
                                int item)
{
    if (item >= item_count)
        return;

    int run = run_indices[item] - 1;
    if (StartsRun(values, item))
        run_values[run] = values[item];
    if (EndsRun(values, item, item_count))
        run_ends[run] = item + 1;
}

[shader("compute")]
[numthreads(256, 1, 1)]
void MarkRunStartsUint(uniform ArrayView<uint> values,
                       uniform ArrayView<int> run_indices,
                       uniform ItemLimit items,
                       uint3 thread: SV_DispatchThreadID)
{
    MarkRunStarts(values, run_indices, items, int(thread.x));
}

[shader("compute")]
[numthreads(256, 1, 1)]
void MarkRunStartsUint64(uniform ArrayView<uint64_t> values,
                         uniform ArrayView<int> run_indices,
                         uniform ItemLimit items,
                         uint3 thread: SV_DispatchThreadID)
{
    MarkRunStarts(values, run_indices, items, int(thread.x));
}

[shader("compute")]
[numthreads(256, 1, 1)]
void WriteRunsUint(uniform ArrayView<uint> values,
                   uniform ArrayView<int> run_indices,
                   uniform ArrayView<uint> run_values,
                   uniform ArrayView<int> run_ends,
                   uniform ItemLimit items,
                   uint3 thread: SV_DispatchThreadID)
{
    WriteRuns(values, run_indices, run_values, run_ends, CountItems(items), int(thread.x));
}

[shader("compute")]
[numthreads(256, 1, 1)]
void WriteRunsUint64(uniform ArrayView<uint64_t> values,
                     uniform ArrayView<int> run_indices,
                     uniform ArrayView<uint64_t> run_values,
                     uniform ArrayView<int> run_ends,
                     uniform ItemLimit items,
                     uint3 thread: SV_DispatchThreadID)
{
    WriteRuns(values, run_indices, run_values, run_ends, CountItems(items), int(thread.x));
}

[shader("compute")]
[numthreads(256, 1, 1)]
void MeasureRuns(uniform ArrayView<int> run_indices,
                 uniform ArrayView<int> run_ends,
                 uniform ArrayView<int> run_lengths,
                 uniform ArrayView<int> run_count,
                 uniform ItemLimit items,
                 uint3 thread: SV_DispatchThreadID)
{
    int run = int(thread.x);
    int total = run_indices[items.capacity - 1];
    if (run == 0)
        run_count[0] = total;
    if (run >= total)
        return;

    int start = run > 0 ? run_ends[run - 1] : 0;
    run_lengths[run] = run_ends[run] - start;
}

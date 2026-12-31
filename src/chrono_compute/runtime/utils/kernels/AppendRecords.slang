// SPDX-License-Identifier: BSD-3-Clause

#define CHRONO_COMPUTE_REPORTS
#include "chrono_compute/runtime/array/AppendArrayView.h"

[shader("compute")]
[numthreads(1, 1, 1)]
void OpenAppendLog(uniform Ptr<AppendLog> log, uniform AppendLog opened, uniform Ptr<int> count)
{
    AppendLog started = opened;
    started.first = *count;
    *log = started;
}

[shader("compute")]
[numthreads(1, 1, 1)]
void ReportAppendOverflow(uniform Ptr<AppendLog> log,
                          uniform Ptr<int> count,
                          uniform int array_size,
                          uniform uint64_t appending_kernel)
{
    AppendLog filled = *log;
    int item_count = *count - filled.first;
    bool has_room = filled.first < array_size;
    if (!has_room || item_count <= filled.capacity)
        return;

    index_fault_block[0].append_overflow.item_count = item_count;
    index_fault_block[0].append_overflow.capacity = filled.capacity;
    index_fault_block[0].append_overflow.required_size = *count;
    index_fault_block[0].append_overflow.kernel_hash = appending_kernel;
}

[shader("compute")]
[numthreads(256, 1, 1)]
void KeyRecords(uniform Ptr<AppendLog> log,
                uniform Ptr<int> count,
                uniform Ptr<uint> keys,
                uniform Ptr<int> order,
                uniform int launched_threads,
                uniform int record_count,
                uniform int thread_count,
                uint3 thread: SV_DispatchThreadID)
{
    AppendLog filled = *log;
    int item_count = *count - filled.first;
    for (int record = int(thread.x); record < record_count; record += thread_count)
    {
        keys[record] = record < item_count ? filled.threads[record] : uint(launched_threads);
        order[record] = record;
    }
}

[shader("compute")]
[numthreads(256, 1, 1)]
void KeepRecords(uniform Ptr<AppendLog> log,
                 uniform Ptr<int> count,
                 uniform Ptr<int> order,
                 uniform Ptr<uint> items,
                 uniform int words_per_item,
                 uniform int array_size,
                 uniform int kept_count,
                 uniform int thread_count,
                 uint3 thread: SV_DispatchThreadID)
{
    AppendLog filled = *log;
    int end = min(*count, array_size);
    for (int record = int(thread.x); record < kept_count; record += thread_count)
    {
        int slot = filled.first + record;
        if (slot >= end)
            return;

        int64_t target = int64_t(slot) * words_per_item;
        int64_t source = int64_t(order[record]) * words_per_item;
        for (int word = 0; word < words_per_item; ++word)
            items[target + word] = filled.items[source + word];
    }
}

// SPDX-License-Identifier: BSD-3-Clause

#include "chrono_compute/runtime/array/tape/kernels/OverwriteCheck.h"
#include "chrono_compute/runtime/types/ArrayView.h"

[shader("compute")]
[numthreads(256, 1, 1)]
void CompareArray(uniform ArrayComparison comparison, uint3 thread: SV_DispatchThreadID)
{
    Ptr<OverwriteRecord> record = Ptr<OverwriteRecord>(comparison.record);

    int stride = comparison.thread_count;
    for (int element = int(thread.x); element < comparison.element_count; element += stride)
    {
        uint64_t value = LocateElement(comparison.values, element);
        CompareWithRecord(record, element, value, comparison.word_count);
    }
}

[shader("compute")]
[numthreads(64, 1, 1)]
void ResetRecords(uniform ArrayView<uint64_t> records, uint3 thread: SV_DispatchThreadID)
{
    int check = int(thread.x);
    if (check < Length(records))
        Ptr<OverwriteRecord>(records[check])->first_overwritten = no_overwritten_element;
}

[shader("compute")]
[numthreads(64, 1, 1)]
void GatherOverwrites(uniform ArrayView<uint64_t> records,
                      uniform ArrayView<int> elements,
                      uint3 thread: SV_DispatchThreadID)
{
    int check = int(thread.x);
    if (check < Length(records))
        elements[check] = Ptr<OverwriteRecord>(records[check])->first_overwritten;
}

// SPDX-License-Identifier: BSD-3-Clause

#include "chrono_compute/collections/FreeList.slang"
#include "chrono_compute/runtime/types/ArrayView.h"
#include "chrono_compute/runtime/utils/kernels/ItemLimit.h"

[shader("compute")]
[numthreads(256, 1, 1)]
void FillFreeIndices(uniform ArrayView<int> stack,
                     uniform int first_slot,
                     uniform int highest_index,
                     uniform int thread_count,
                     uint3 thread: SV_DispatchThreadID)
{
    for (int slot = first_slot + int(thread.x); slot < Length(stack); slot += thread_count)
        stack[slot] = highest_index - (slot - first_slot);
}

[shader("compute")]
[numthreads(256, 1, 1)]
void AcquireFreeIndices(uniform uint64_t list,
                        uniform ArrayView<int> indices,
                        uniform ItemLimit items,
                        uniform int thread_count,
                        uint3 thread: SV_DispatchThreadID)
{
    int item_count = CountItems(items);
    for (int item = int(thread.x); item < item_count; item += thread_count)
        indices[item] = FreeListAcquire(list);
}

[shader("compute")]
[numthreads(256, 1, 1)]
void ReleaseFreeIndices(uniform uint64_t list,
                        uniform ArrayView<int> indices,
                        uniform ItemLimit items,
                        uniform int thread_count,
                        uint3 thread: SV_DispatchThreadID)
{
    int item_count = CountItems(items);
    for (int item = int(thread.x); item < item_count; item += thread_count)
        FreeListRelease(list, indices[item]);
}

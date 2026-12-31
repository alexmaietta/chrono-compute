// SPDX-License-Identifier: BSD-3-Clause

#include "chrono_compute/runtime/types/ArrayView.h"
#include "chrono_compute/runtime/utils/kernels/ItemLimit.h"

bool ReadFlag(ArrayView<uint8_t> flags, int item, int flag_size)
{
    Ptr<uint8_t> flag = flags.Offset(int64_t(item) * flags.strides[0]);
    if (flag_size == int(sizeof(int)))
        return *Ptr<int>(uint64_t(flag)) != 0;
    return *flag != 0;
}

bool IsSelected(ArrayView<int> ranks, int item)
{
    return ranks[item] != (item > 0 ? ranks[item - 1] : 0);
}

void CopyElement(ArrayView<uint> values, int item, ArrayView<uint> targets, int slot, int word_count)
{
    Ptr<uint> source = values.Locate(item);
    Ptr<uint> target = targets.Locate(slot);
    for (int word = 0; word < word_count; ++word)
        target[word] = source[word];
}

[shader("compute")]
[numthreads(256, 1, 1)]
void MarkFlags(uniform ArrayView<uint8_t> flags,
               uniform ArrayView<int> ranks,
               uniform ItemLimit items,
               uniform int flag_size,
               uniform int thread_count,
               uint3 thread: SV_DispatchThreadID)
{
    int item_count = CountItems(items);
    for (int item = int(thread.x); item < items.capacity; item += thread_count)
        ranks[item] = item < item_count && ReadFlag(flags, item, flag_size) ? 1 : 0;
}

[shader("compute")]
[numthreads(256, 1, 1)]
void MoveSelected(uniform ArrayView<uint> values,
                  uniform ArrayView<int> ranks,
                  uniform ArrayView<uint> selected,
                  uniform ItemLimit items,
                  uniform int word_count,
                  uniform int thread_count,
                  uint3 thread: SV_DispatchThreadID)
{
    int item_count = CountItems(items);
    for (int item = int(thread.x); item < item_count; item += thread_count)
    {
        int slot = ranks[item] - 1;
        if (IsSelected(ranks, item) && slot < Length(selected))
            CopyElement(values, item, selected, slot, word_count);
    }
}

[shader("compute")]
[numthreads(256, 1, 1)]
void ListSelected(uniform ArrayView<int> ranks,
                  uniform ArrayView<int> indices,
                  uniform ItemLimit items,
                  uniform int thread_count,
                  uint3 thread: SV_DispatchThreadID)
{
    int item_count = CountItems(items);
    for (int item = int(thread.x); item < item_count; item += thread_count)
    {
        int slot = ranks[item] - 1;
        if (IsSelected(ranks, item) && slot < Length(indices))
            indices[slot] = item;
    }
}

[shader("compute")]
[numthreads(256, 1, 1)]
void MovePartitioned(uniform ArrayView<uint> values,
                     uniform ArrayView<int> ranks,
                     uniform ArrayView<uint> partitioned,
                     uniform ItemLimit items,
                     uniform int word_count,
                     uniform int thread_count,
                     uint3 thread: SV_DispatchThreadID)
{
    int item_count = CountItems(items);
    int selected_count = ranks[items.capacity - 1];
    for (int item = int(thread.x); item < item_count; item += thread_count)
    {
        int rank = ranks[item];
        int slot = IsSelected(ranks, item) ? rank - 1 : selected_count + item - rank;
        CopyElement(values, item, partitioned, slot, word_count);
    }
}

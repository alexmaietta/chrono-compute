// SPDX-License-Identifier: BSD-3-Clause

#include "chrono_compute/collections/HashMap.slang"
#include "chrono_compute/runtime/types/ArrayView.h"
#include "chrono_compute/runtime/utils/kernels/ItemLimit.h"

[shader("compute")]
[numthreads(256, 1, 1)]
void InsertHashMapKeys(uniform uint64_t map,
                       uniform ArrayView<uint64_t> keys,
                       uniform ArrayView<int> values,
                       uniform ItemLimit items,
                       uniform int thread_count,
                       uint3 thread: SV_DispatchThreadID)
{
    int item_count = CountItems(items);
    for (int item = int(thread.x); item < item_count; item += thread_count)
        HashMapInsert(map, keys[item], values[item]);
}

[shader("compute")]
[numthreads(256, 1, 1)]
void FindHashMapKeys(uniform uint64_t map,
                     uniform ArrayView<uint64_t> keys,
                     uniform ArrayView<int> values,
                     uniform int missing_value,
                     uniform ItemLimit items,
                     uniform int thread_count,
                     uint3 thread: SV_DispatchThreadID)
{
    int item_count = CountItems(items);
    for (int item = int(thread.x); item < item_count; item += thread_count)
    {
        int entry = HashMapFind(map, keys[item]);
        values[item] = entry == hash_map_no_entry ? missing_value : HashMapGetValue(map, entry);
    }
}

[shader("compute")]
[numthreads(256, 1, 1)]
void EraseHashMapKeys(uniform uint64_t map,
                      uniform ArrayView<uint64_t> keys,
                      uniform ItemLimit items,
                      uniform int thread_count,
                      uint3 thread: SV_DispatchThreadID)
{
    int item_count = CountItems(items);
    for (int item = int(thread.x); item < item_count; item += thread_count)
        HashMapErase(map, keys[item]);
}

[shader("compute")]
[numthreads(256, 1, 1)]
void InsertHashMapEntries(uniform uint64_t map,
                          uniform DevicePointer<uint> key_words,
                          uniform DevicePointer<int> values,
                          uniform int entry_count,
                          uniform int thread_count,
                          uint3 thread: SV_DispatchThreadID)
{
    for (int entry = int(thread.x); entry < entry_count; entry += thread_count)
        HashMapInsert(map, DeviceKeySlots.Load(key_words, entry), values[entry]);
}

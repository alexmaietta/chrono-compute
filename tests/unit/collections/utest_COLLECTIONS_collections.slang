// SPDX-License-Identifier: BSD-3-Clause

#include "chrono_compute/collections/FreeList.slang"
#include "chrono_compute/collections/HashMap.slang"
#include "chrono_compute/runtime/types/ArrayView.h"

[shader("compute")]
[numthreads(64, 1, 1)]
void ClaimTiles(uniform uint64_t map,
                uniform uint64_t pool,
                uniform ArrayView<uint64_t> keys,
                uniform ArrayView<int> claimed,
                uint3 thread: SV_DispatchThreadID)
{
    int item = int(thread.x);
    if (item >= Length(keys))
        return;

    HashMapEntry entry = HashMapInsert(map, keys[item], -1);
    claimed[item] = entry.is_new ? 1 : 0;
    if (entry.is_new)
        HashMapSetValue(map, entry.index, FreeListAcquire(pool));
}

[shader("compute")]
[numthreads(64, 1, 1)]
void ClaimSplitKeys(uniform uint64_t map,
                    uniform ArrayView<uint64_t> keys,
                    uniform ArrayView<int> values,
                    uniform ArrayView<int> claimed,
                    uint3 thread: SV_DispatchThreadID)
{
    int item = int(thread.x);
    if (item >= Length(keys))
        return;

    HashMapEntry entry = HashMapInsert<SplitKeySlots>(map, keys[item], values[item]);
    claimed[item] = entry.is_new ? 1 : 0;
}

[shader("compute")]
[numthreads(64, 1, 1)]
void FindSplitKeys(uniform uint64_t map,
                   uniform ArrayView<uint64_t> keys,
                   uniform ArrayView<int> values,
                   uniform ArrayView<uint64_t> stored,
                   uint3 thread: SV_DispatchThreadID)
{
    int item = int(thread.x);
    if (item >= Length(keys))
        return;

    int entry = HashMapFind<SplitKeySlots>(map, keys[item]);
    if (entry == hash_map_no_entry)
        return;
    values[item] = HashMapGetValue(map, entry);
    stored[item] = SplitKeySlots.Load(Ptr<HashMapData>(map)->key_words, entry);
}

[shader("compute")]
[numthreads(64, 1, 1)]
void EraseSplitKeys(uniform uint64_t map,
                    uniform ArrayView<uint64_t> keys,
                    uniform ArrayView<int> erased,
                    uint3 thread: SV_DispatchThreadID)
{
    int item = int(thread.x);
    if (item < Length(keys))
        erased[item] = HashMapErase<SplitKeySlots>(map, keys[item]) ? 1 : 0;
}

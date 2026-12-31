// SPDX-License-Identifier: BSD-3-Clause

#pragma once

#include "chrono_compute/collections/HashMapData.h"
#include "chrono_compute/collections/HashMapSlots.slang"

namespace chrono_compute {

static const int hash_map_no_entry = -1;

struct HashMapEntry {
    int index;
    bool is_new;
}

bool IsHashMapKey(uint64_t key)
{
    return key != hash_map_empty_key && key != hash_map_erased_key;
}

uint64_t MixHashMapKey(uint64_t key)
{
    static const uint64_t shift = 33;
    static const uint64_t first_multiplier = 0xFF51AFD7ED558CCDull;
    static const uint64_t second_multiplier = 0xC4CEB9FE1A85EC53ull;

    uint64_t hash = key;
    hash ^= hash >> shift;
    hash *= first_multiplier;
    hash ^= hash >> shift;
    hash *= second_multiplier;
    hash ^= hash >> shift;
    return hash;
}

extension HashMapData {
    int FindFirstEntry(uint64_t key)
    {
        return int(MixHashMapKey(key) & uint64_t(table_size - 1));
    }

    int FindNextEntry(int entry)
    {
        return (entry + 1) & (table_size - 1);
    }

    int Find<Slots : IHashMapSlots>(uint64_t key)
    {
        if (!IsHashMapKey(key))
            return hash_map_no_entry;

        int entry = FindFirstEntry(key);
        for (int probe = 0; probe < table_size; ++probe)
        {
            HashMapSlotState state = Slots.Compare(key_words, entry, key);
            if (state == HashMapSlotState.Match)
                return entry;
            if (state == HashMapSlotState.Empty)
                return hash_map_no_entry;
            entry = FindNextEntry(entry);
        }
        return hash_map_no_entry;
    }
}

int HashMapFind<Slots : IHashMapSlots = DeviceKeySlots>(uint64_t id, uint64_t key)
{
    HashMapData map = *Ptr<HashMapData>(id);
    return map.Find<Slots>(key);
}

int HashMapGetValue(uint64_t id, int entry)
{
    return Ptr<HashMapData>(id)->values[entry];
}

void HashMapSetValue(uint64_t id, int entry, int value)
{
    if (!is_backward_pass)
        Ptr<HashMapData>(id)->values[entry] = value;
}

HashMapEntry HashMapInsert<Slots : IHashMapSlots = DeviceKeySlots>(
    uint64_t id,
    uint64_t key,
    int value)
{
    Ptr<HashMapData> shared = Ptr<HashMapData>(id);
    HashMapData map = *shared;
    if (is_backward_pass || !IsHashMapKey(key))
        return { map.Find<Slots>(key), false };

    int entry = map.FindFirstEntry(key);
    for (int probe = 0; probe < map.table_size; ++probe)
    {
        HashMapSlotState state = Slots.Claim(map.key_words, entry, key);
        if (state == HashMapSlotState.Claimed)
        {
            map.values[entry] = value;
            InterlockedAdd(shared->live_count, 1);
            InterlockedAdd(shared->occupied_count, 1);
            return { entry, true };
        }
        if (state == HashMapSlotState.Match)
            return { entry, false };
        entry = map.FindNextEntry(entry);
    }

    InterlockedAdd(shared->failed_count, 1);
    return { hash_map_no_entry, false };
}

bool HashMapErase<Slots : IHashMapSlots = DeviceKeySlots>(uint64_t id, uint64_t key)
{
    Ptr<HashMapData> shared = Ptr<HashMapData>(id);
    HashMapData map = *shared;
    int entry = map.Find<Slots>(key);
    if (is_backward_pass || entry == hash_map_no_entry)
        return false;

    bool is_erased_here = Slots.Erase(map.key_words, entry, key);
    if (is_erased_here)
        InterlockedAdd(shared->live_count, -1);
    return is_erased_here;
}

}  // namespace chrono_compute

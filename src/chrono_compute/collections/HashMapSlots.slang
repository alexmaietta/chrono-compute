// SPDX-License-Identifier: BSD-3-Clause

#pragma once

#include "chrono_compute/collections/HashMapData.h"
#include "chrono_compute/runtime/atomics/AtomicOperations.slang"

namespace chrono_compute {

enum HashMapSlotState {
    Empty,
    Claimed,
    Match,
    Other
}

interface IHashMapSlots {
    static uint64_t Load(Ptr<uint> key_words, int entry);
    static HashMapSlotState Compare(Ptr<uint> key_words, int entry, uint64_t key);
    static HashMapSlotState Claim(Ptr<uint> key_words, int entry, uint64_t key);
    static bool Erase(Ptr<uint> key_words, int entry, uint64_t key);
}

HashMapSlotState CompareSlotWord<Word : __BuiltinIntegerType>(Word stored, Word wanted)
{
    if (stored == wanted)
        return HashMapSlotState.Match;
    Word empty = ~Word(0);
    return stored == empty ? HashMapSlotState.Empty : HashMapSlotState.Other;
}

HashMapSlotState ClaimSlotWord<Word : __BuiltinIntegerType & IArithmeticAtomicable>(
    Ptr<Word> address,
    Word wanted)
{
    HashMapSlotState state = CompareSlotWord<Word>(*address, wanted);
    if (state != HashMapSlotState.Empty)
        return state;

    Word empty = ~Word(0);
    Word found = CompareExchange<Word>(address, empty, wanted);
    return found == empty ? HashMapSlotState.Claimed : CompareSlotWord<Word>(found, wanted);
}

struct WholeKeySlots : IHashMapSlots {
    static Ptr<uint64_t> Locate(Ptr<uint> key_words, int entry)
    {
        return Ptr<uint64_t>(uint64_t(key_words)) + entry;
    }

    static uint64_t Load(Ptr<uint> key_words, int entry)
    {
        return *Locate(key_words, entry);
    }

    static HashMapSlotState Compare(Ptr<uint> key_words, int entry, uint64_t key)
    {
        return CompareSlotWord<uint64_t>(*Locate(key_words, entry), key);
    }

    static HashMapSlotState Claim(Ptr<uint> key_words, int entry, uint64_t key)
    {
        return ClaimSlotWord<uint64_t>(Locate(key_words, entry), key);
    }

    static bool Erase(Ptr<uint> key_words, int entry, uint64_t key)
    {
        return CompareExchange<uint64_t>(Locate(key_words, entry), key, hash_map_erased_key) == key;
    }
}

struct SplitKeySlots : IHashMapSlots {
    static const int word_count = split_key_word_count;
    static const int last_word = word_count - 1;
    static const int bits_per_word = 21;
    static const uint word_mask = (1u << bits_per_word) - 1u;
    static const uint empty_word = 0xFFFFFFFFu;
    static const uint erased_word = 0xFFFFFFFEu;

    static Ptr<uint> Locate(Ptr<uint> key_words, int entry)
    {
        return key_words + entry * word_count;
    }

    static uint3 Split(uint64_t key)
    {
        return uint3(
            uint(key >> (2 * bits_per_word)), uint(key >> bits_per_word) & word_mask,
            uint(key) & word_mask);
    }

    static uint64_t Join(uint3 words)
    {
        return (uint64_t(words.x) << (2 * bits_per_word)) | (uint64_t(words.y) << bits_per_word) |
               uint64_t(words.z);
    }

    static uint64_t Load(Ptr<uint> key_words, int entry)
    {
        Ptr<uint> slot = Locate(key_words, entry);
        uint3 words = uint3(slot[0], slot[1], slot[2]);
        if (any(words == empty_word))
            return hash_map_empty_key;
        return words.z == erased_word ? hash_map_erased_key : Join(words);
    }

    static HashMapSlotState Compare(Ptr<uint> key_words, int entry, uint64_t key)
    {
        Ptr<uint> slot = Locate(key_words, entry);
        uint3 words = Split(key);
        for (int i = 0; i < word_count; ++i)
        {
            HashMapSlotState state = CompareSlotWord<uint>(slot[i], words[i]);
            if (state != HashMapSlotState.Match)
                return state;
        }
        return HashMapSlotState.Match;
    }

    static HashMapSlotState Claim(Ptr<uint> key_words, int entry, uint64_t key)
    {
        Ptr<uint> slot = Locate(key_words, entry);
        uint3 words = Split(key);
        for (int i = 0; i < last_word; ++i)
        {
            if (ClaimSlotWord<uint>(slot + i, words[i]) == HashMapSlotState.Other)
                return HashMapSlotState.Other;
        }
        return ClaimSlotWord<uint>(slot + last_word, words[last_word]);
    }

    static bool Erase(Ptr<uint> key_words, int entry, uint64_t key)
    {
        Ptr<uint> word = Locate(key_words, entry) + last_word;
        uint wanted = Split(key)[last_word];
        return CompareExchange<uint>(word, wanted, erased_word) == wanted;
    }
}

struct DeviceKeySlots : IHashMapSlots {
    static uint64_t Load(Ptr<uint> key_words, int entry)
    {
        __target_switch
        {
        case metal:
            return SplitKeySlots.Load(key_words, entry);
        default:
            return WholeKeySlots.Load(key_words, entry);
        }
    }

    static HashMapSlotState Compare(Ptr<uint> key_words, int entry, uint64_t key)
    {
        __target_switch
        {
        case metal:
            return SplitKeySlots.Compare(key_words, entry, key);
        default:
            return WholeKeySlots.Compare(key_words, entry, key);
        }
    }

    static HashMapSlotState Claim(Ptr<uint> key_words, int entry, uint64_t key)
    {
        __target_switch
        {
        case metal:
            return SplitKeySlots.Claim(key_words, entry, key);
        default:
            return WholeKeySlots.Claim(key_words, entry, key);
        }
    }

    static bool Erase(Ptr<uint> key_words, int entry, uint64_t key)
    {
        __target_switch
        {
        case metal:
            return SplitKeySlots.Erase(key_words, entry, key);
        default:
            return WholeKeySlots.Erase(key_words, entry, key);
        }
    }
}

}  // namespace chrono_compute

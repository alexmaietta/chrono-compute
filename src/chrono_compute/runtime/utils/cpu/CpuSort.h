// SPDX-License-Identifier: BSD-3-Clause

#pragma once

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <type_traits>
#include <utility>
#include <vector>

#include "chrono_compute/runtime/backends/cpu/CpuPool.h"
#include "chrono_compute/runtime/utils/cpu/CpuItems.h"
#include "chrono_compute/runtime/utils/kernels/SortPass.h"

namespace chrono_compute::utils {

template <typename Key, typename Value>
struct SortColumns {
    Key* keys;
    Value* values;

    SortColumns Skip(int64_t item_count) const
    {
        return {keys + item_count, values + item_count};
    }
};

template <typename Key, SortKeyKind Kind>
Key OrderKey(Key key)
{
    constexpr int32_t sign_bit = std::numeric_limits<Key>::digits - 1;
    constexpr Key sign = Key{1} << sign_bit;
    if constexpr (Kind == SortKeyKind::Unsigned)
        return key;
    else if constexpr (Kind == SortKeyKind::Signed)
        return key ^ sign;
    else
        return key ^ (static_cast<Key>(Key{0} - (key >> sign_bit)) | sign);
}

template <typename Key, typename Value, SortKeyKind Kind>
class CpuPairSorter {
  public:
    CpuPairSorter(CpuPool& pool, const SortBits& bits)
        : m_pool(pool),
          m_bits(bits)
    {
    }

    void Sort(
        const SortColumns<Key, Value>& items,
        const SortColumns<Key, Value>& scratch,
        int64_t item_count
    )
    {
        constexpr int64_t largest_insertion_sort = 48;
        if (item_count <= largest_insertion_sort)
            SortByInsertion(items, item_count);
        else
            SortByDigits(items, scratch, item_count);
    }

  private:
    using DigitSlots = std::array<uint32_t, sort_digit_count>;

    struct Digit {
        int32_t shift;
        Key mask;

        uint32_t Extract(Key key) const
        {
            return static_cast<uint32_t>((OrderKey<Key, Kind>(key) >> shift) & mask);
        }
    };

    void SortByInsertion(const SortColumns<Key, Value>& items, int64_t item_count) const
    {
        const Key mask = std::numeric_limits<Key>::max() >>
                         (std::numeric_limits<Key>::digits - (m_bits.end - m_bits.begin));
        const auto order = [&](Key key) {
            return (OrderKey<Key, Kind>(key) >> m_bits.begin) & mask;
        };

        for (int64_t item = 1; item < item_count; ++item)
        {
            const Key key = items.keys[item];
            const Value value = items.values[item];
            const Key rank = order(key);

            int64_t slot = item;
            for (; slot > 0 && order(items.keys[slot - 1]) > rank; --slot)
            {
                items.keys[slot] = items.keys[slot - 1];
                items.values[slot] = items.values[slot - 1];
            }
            items.keys[slot] = key;
            items.values[slot] = value;
        }
    }

    void SortByDigits(
        const SortColumns<Key, Value>& items,
        const SortColumns<Key, Value>& scratch,
        int64_t item_count
    )
    {
        constexpr CpuChunkLimits limits = {16384, 64};
        const CpuChunks chunks(m_pool, item_count, limits);
        m_slots.resize(static_cast<size_t>(chunks.GetCount()));

        SortColumns<Key, Value> source = items;
        SortColumns<Key, Value> target = scratch;
        for (int32_t shift = m_bits.begin; shift < m_bits.end; shift += sort_digit_bits)
        {
            const int32_t bit_count = std::min(sort_digit_bits, m_bits.end - shift);
            const Digit digit = {shift, static_cast<Key>((Key{1} << bit_count) - 1)};

            CountDigits(chunks, source, digit);
            if (HasSingleDigit(digit.Extract(source.keys[0]), item_count))
                continue;

            PlaceDigits();
            Scatter(chunks, source, target, digit);
            std::swap(source, target);
        }

        if (source.keys != items.keys)
            Copy(chunks, source, items);
    }

    void CountDigits(
        const CpuChunks& chunks,
        const SortColumns<Key, Value>& source,
        const Digit& digit
    )
    {
        chunks.ForEach([&](int64_t chunk, int64_t begin, int64_t end) {
            DigitSlots counts = {};
            for (int64_t item = begin; item < end; ++item)
                ++counts[digit.Extract(source.keys[item])];
            m_slots[chunk] = counts;
        });
    }

    bool HasSingleDigit(uint32_t first_digit, int64_t item_count) const
    {
        int64_t count = 0;
        for (const DigitSlots& slots : m_slots)
            count += slots[first_digit];
        return count == item_count;
    }

    void PlaceDigits()
    {
        uint32_t next = 0;
        for (int32_t digit = 0; digit < sort_digit_count; ++digit)
        {
            for (DigitSlots& slots : m_slots)
                next += std::exchange(slots[digit], next);
        }
    }

    void Scatter(
        const CpuChunks& chunks,
        const SortColumns<Key, Value>& source,
        const SortColumns<Key, Value>& target,
        const Digit& digit
    )
    {
        chunks.ForEach([&](int64_t chunk, int64_t begin, int64_t end) {
            DigitSlots slots = m_slots[chunk];
            for (int64_t item = begin; item < end; ++item)
            {
                const Key key = source.keys[item];
                const uint32_t slot = slots[digit.Extract(key)]++;
                target.keys[slot] = key;
                target.values[slot] = source.values[item];
            }
        });
    }

    static void Copy(
        const CpuChunks& chunks,
        const SortColumns<Key, Value>& source,
        const SortColumns<Key, Value>& target
    )
    {
        chunks.ForEach([&](int64_t, int64_t begin, int64_t end) {
            std::copy(source.keys + begin, source.keys + end, target.keys + begin);
            std::copy(source.values + begin, source.values + end, target.values + begin);
        });
    }

    CpuPool& m_pool;
    SortBits m_bits;
    std::vector<DigitSlots> m_slots;
};

struct SegmentBounds {
    const int32_t* starts;
    const int32_t* ends;
    int32_t count;
    int32_t item_count;
};

template <typename Visit>
void VisitSortColumns(
    const SortPairs& pairs,
    size_t key_size,
    size_t value_size,
    const Visit& visit
)
{
    const auto visit_values = [&](auto* keys) {
        using Key = std::remove_pointer_t<decltype(keys)>;
        if (value_size == sizeof(uint32_t))
            visit(
                SortColumns<Key, uint32_t>{keys, reinterpret_cast<uint32_t*>(pairs.values.address)}
            );
        else
            visit(
                SortColumns<Key, uint64_t>{keys, reinterpret_cast<uint64_t*>(pairs.values.address)}
            );
    };

    if (key_size == sizeof(uint32_t))
        visit_values(reinterpret_cast<uint32_t*>(pairs.keys.address));
    else
        visit_values(reinterpret_cast<uint64_t*>(pairs.keys.address));
}

template <typename Key, typename Value, typename Visit>
void VisitPairSorter(CpuPool& pool, const SortBits& bits, const Visit& visit)
{
    switch (bits.key_kind)
    {
    case SortKeyKind::Unsigned:
        visit(CpuPairSorter<Key, Value, SortKeyKind::Unsigned>(pool, bits));
        return;
    case SortKeyKind::Signed:
        visit(CpuPairSorter<Key, Value, SortKeyKind::Signed>(pool, bits));
        return;
    case SortKeyKind::Float:
        visit(CpuPairSorter<Key, Value, SortKeyKind::Float>(pool, bits));
        return;
    }
}

template <typename Key, typename Value>
void SortOnPool(
    CpuPool& pool,
    const SortColumns<Key, Value>& items,
    int64_t item_count,
    const SortBits& bits
)
{
    VisitPairSorter<Key, Value>(pool, bits, [&](auto sorter) {
        sorter.Sort(items, items.Skip(item_count), item_count);
    });
}

template <typename Key, typename Value>
void SortSegmentsOnPool(
    CpuPool& pool,
    const SortColumns<Key, Value>& items,
    const SortColumns<Key, Value>& scratch,
    const SegmentBounds& segments,
    SortKeyKind key_kind
)
{
    constexpr CpuChunkLimits limits = {16, 256};
    const SortBits bits = {key_kind, 0, std::numeric_limits<Key>::digits};

    const CpuChunks chunks(pool, segments.count, limits);
    chunks.ForEach([&](int64_t, int64_t first, int64_t last) {
        VisitPairSorter<Key, Value>(pool, bits, [&](auto sorter) {
            for (int64_t segment = first; segment < last; ++segment)
            {
                const int64_t start = segments.starts[segment];
                const int64_t end = segments.ends[segment];
                const bool holds_items = 0 <= start && start < end && end <= segments.item_count;
                if (holds_items)
                    sorter.Sort(items.Skip(start), scratch.Skip(start), end - start);
            }
        });
    });
}

}  // namespace chrono_compute::utils

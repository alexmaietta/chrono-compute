// SPDX-License-Identifier: BSD-3-Clause

#include <cstdint>
#include <numeric>
#include <vector>

#include <gtest/gtest.h>

#include "chrono_compute/collections/HashMapData.h"
#include "chrono_compute/runtime/array/Array.h"
#include "chrono_compute/runtime/device/TypedKernel.h"
#include "support/DeviceTest.h"
#include "utest_COLLECTIONS_collections_kernels.h"

using namespace chrono_compute;

namespace {

constexpr int32_t table_size = 1024;
constexpr int32_t repeat_count = 4;

int32_t Sum(const std::vector<int32_t>& values)
{
    return std::accumulate(values.begin(), values.end(), 0);
}

class COLLECTIONS_split_keys : public DeviceTest {
  protected:
    COLLECTIONS_split_keys()
        : m_key_words(Full<uint32_t>({table_size * split_key_word_count}, 0xFFFFFFFF, GetStream())),
          m_values(Zeros<int32_t>({table_size}, GetStream())),
          m_map({{m_key_words.GetPtr(), m_values.GetPtr(), table_size, 0, 0, 0}}, GetStream())
    {
        for (int32_t repeat = 0; repeat < repeat_count; ++repeat)
        {
            for (int32_t i = 0; i < table_size; ++i)
            {
                m_keys.push_back(MakeKey(i));
                m_expected.push_back(i);
            }
        }
    }

    static uint64_t MakeKey(int32_t index)
    {
        const uint64_t bits = static_cast<uint64_t>(index);
        const uint64_t top = bits & 7;
        const uint64_t middle = (bits >> 3) & 7;
        const uint64_t bottom = bits >> 6;
        return (~top << 42) | (middle << 21) | bottom;
    }

    static uint32_t CountThreads(const Array<uint64_t>& keys)
    {
        return static_cast<uint32_t>(keys.GetSize());
    }

    int32_t ClaimAll()
    {
        const Array<uint64_t> keys(m_keys, GetStream());
        const Array<int32_t> claimed = Zeros<int32_t>({CountItems()}, GetStream());
        Launch(
            collections_test::ClaimSplitKeys,
            {CountThreads(keys), 1, 1},
            {m_map.GetPtr().address, keys, Array<int32_t>(m_expected, GetStream()), claimed},
            GetStream()
        );
        return Sum(claimed.List(GetStream()));
    }

    int32_t EraseAll()
    {
        const Array<uint64_t> keys(m_keys, GetStream());
        const Array<int32_t> erased = Zeros<int32_t>({CountItems()}, GetStream());
        Launch(
            collections_test::EraseSplitKeys,
            {CountThreads(keys), 1, 1},
            {m_map.GetPtr().address, keys, erased},
            GetStream()
        );
        return Sum(erased.List(GetStream()));
    }

    int32_t CountItems() const
    {
        return static_cast<int32_t>(m_keys.size());
    }

    HashMapData ReadMap() const
    {
        return m_map.List(GetStream())[0];
    }

    Array<uint32_t> m_key_words;
    Array<int32_t> m_values;
    Array<HashMapData> m_map;
    std::vector<uint64_t> m_keys;
    std::vector<int32_t> m_expected;
};

}  // namespace

TEST_F(COLLECTIONS_split_keys, fills_a_whole_table_with_one_entry_per_contended_key)
{
    EXPECT_EQ(ClaimAll(), table_size);

    const Array<uint64_t> keys(m_keys, GetStream());
    const Array<int32_t> found = Full<int32_t>({CountItems()}, -1, GetStream());
    const Array<uint64_t> stored = Zeros<uint64_t>({CountItems()}, GetStream());
    Launch(
        collections_test::FindSplitKeys,
        {CountThreads(keys), 1, 1},
        {m_map.GetPtr().address, keys, found, stored},
        GetStream()
    );

    EXPECT_EQ(found.List(GetStream()), m_expected);
    EXPECT_EQ(stored.List(GetStream()), m_keys);
    EXPECT_EQ(ReadMap().occupied_count, table_size);
    EXPECT_EQ(ReadMap().failed_count, 0);
}

TEST_F(COLLECTIONS_split_keys, erases_each_key_once_and_keeps_its_slot_taken)
{
    ClaimAll();

    EXPECT_EQ(EraseAll(), table_size);
    EXPECT_EQ(EraseAll(), 0);
    EXPECT_EQ(ReadMap().live_count, 0);

    EXPECT_EQ(ClaimAll(), 0);
    EXPECT_EQ(ReadMap().failed_count, CountItems());
}

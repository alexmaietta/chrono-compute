// SPDX-License-Identifier: BSD-3-Clause

#include <algorithm>
#include <cstdint>
#include <numeric>
#include <vector>

#include <gtest/gtest.h>

#include "chrono_compute/collections/FreeList.h"
#include "chrono_compute/collections/HashMap.h"
#include "chrono_compute/runtime/array/Array.h"
#include "chrono_compute/runtime/core/Error.h"
#include "chrono_compute/runtime/device/Capture.h"
#include "chrono_compute/runtime/device/TypedKernel.h"
#include "support/DeviceTest.h"
#include "utest_COLLECTIONS_collections_kernels.h"

using namespace chrono_compute;

namespace {

constexpr int32_t key_count = 500;

std::vector<uint64_t> SpreadKeys(int32_t count, uint64_t first = 0)
{
    constexpr uint64_t spacing = (uint64_t{1} << 40) + 4096;
    std::vector<uint64_t> keys;
    for (int32_t i = 0; i < count; ++i)
        keys.push_back((first + static_cast<uint64_t>(i)) * spacing);
    return keys;
}

std::vector<int32_t> CountUp(int32_t count)
{
    std::vector<int32_t> values(static_cast<size_t>(count));
    std::iota(values.begin(), values.end(), 0);
    return values;
}

class COLLECTIONS_hash_map : public DeviceTest {
  protected:
    static HashMap FillMap(int32_t capacity, const std::vector<uint64_t>& keys)
    {
        HashMap map(capacity, GetStream());
        const Array<int32_t> values(CountUp(static_cast<int32_t>(keys.size())), GetStream());
        map.Insert(Array<uint64_t>(keys, GetStream()), values, GetStream());
        return map;
    }

    static std::vector<int32_t> FindValues(const HashMap& map, const std::vector<uint64_t>& keys)
    {
        const Array<int32_t> found =
            Zeros<int32_t>({static_cast<int32_t>(keys.size())}, GetStream());
        map.Find(Array<uint64_t>(keys, GetStream()), found, GetStream());
        return found.List(GetStream());
    }
};

}  // namespace

TEST_F(COLLECTIONS_hash_map, finds_inserted_keys_and_misses_others)
{
    const HashMap map = FillMap(key_count, SpreadKeys(key_count));

    EXPECT_EQ(FindValues(map, SpreadKeys(key_count)), CountUp(key_count));
    EXPECT_EQ(FindValues(map, SpreadKeys(3, key_count)), (std::vector<int32_t>{-1, -1, -1}));
    EXPECT_EQ(map.GetCount(GetStream()), key_count);
}

TEST_F(COLLECTIONS_hash_map, keeps_one_entry_for_repeated_keys)
{
    std::vector<uint64_t> keys(key_count, 42);
    const HashMap map = FillMap(key_count, keys);

    EXPECT_EQ(map.GetCount(GetStream()), 1);
}

TEST_F(COLLECTIONS_hash_map, finds_keys_that_probed_past_erased_ones)
{
    const std::vector<uint64_t> keys = SpreadKeys(key_count);
    HashMap map = FillMap(key_count, keys);
    const std::vector<uint64_t> erased(keys.begin(), keys.begin() + key_count / 2);
    const std::vector<uint64_t> kept(keys.begin() + key_count / 2, keys.end());
    std::vector<int32_t> kept_values = CountUp(key_count);
    kept_values.erase(kept_values.begin(), kept_values.begin() + key_count / 2);

    map.Erase(Array<uint64_t>(erased, GetStream()), GetStream());
    EXPECT_EQ(FindValues(map, kept), kept_values);
    EXPECT_EQ(FindValues(map, erased), std::vector<int32_t>(erased.size(), -1));

    map.Rebuild(GetStream());
    EXPECT_EQ(FindValues(map, kept), kept_values);
    EXPECT_EQ(map.GetCount(GetStream()), static_cast<int32_t>(kept.size()));
}

TEST_F(COLLECTIONS_hash_map, grows_after_overflowing_without_losing_keys)
{
    constexpr int32_t capacity = 16;
    const std::vector<uint64_t> keys = SpreadKeys(key_count);
    HashMap map = FillMap(capacity, keys);
    const uint64_t id = map.GetId();
    ASSERT_TRUE(map.HasOverflowed(GetStream()));
    EXPECT_EQ(map.GetFailedCount(GetStream()), key_count - map.GetTableSize());

    EXPECT_TRUE(map.Grow(GetStream()));
    map.Insert(
        Array<uint64_t>(keys, GetStream()),
        Array<int32_t>(CountUp(key_count), GetStream()),
        GetStream()
    );

    EXPECT_EQ(FindValues(map, keys), CountUp(key_count));
    EXPECT_FALSE(map.Grow(GetStream()));
    EXPECT_EQ(map.GetId(), id);
}

TEST_F(COLLECTIONS_hash_map, takes_a_key_count_from_the_device)
{
    const std::vector<uint64_t> keys = SpreadKeys(key_count);
    HashMap map(key_count, GetStream());

    map.Insert(
        Array<uint64_t>(keys, GetStream()),
        Array<int32_t>(CountUp(key_count), GetStream()),
        GetStream(),
        Array<int32_t>({3}, GetStream())
    );

    EXPECT_EQ(map.GetCount(GetStream()), 3);
}

TEST_F(COLLECTIONS_hash_map, replays_captured_inserts_like_eager_ones)
{
    const Array<uint64_t> keys(SpreadKeys(key_count), GetStream());
    const Array<int32_t> values(CountUp(key_count), GetStream());
    HashMap map(key_count, GetStream());

    CaptureBegin(GetStream());
    map.Clear(GetStream());
    map.Insert(keys, values, GetStream());
    map.Rebuild(GetStream());
    const Graph graph = CaptureEnd(GetStream());
    CaptureLaunch(graph, GetStream());
    CaptureLaunch(graph, GetStream());

    EXPECT_EQ(FindValues(map, SpreadKeys(key_count)), CountUp(key_count));
    EXPECT_EQ(map.GetCount(GetStream()), key_count);
}

TEST_F(COLLECTIONS_hash_map, gives_each_new_key_one_slot_of_a_pool)
{
    constexpr int32_t distinct_count = 100;
    std::vector<uint64_t> keys;
    for (int32_t repeat = 0; repeat < 5; ++repeat)
        for (const uint64_t key : SpreadKeys(distinct_count))
            keys.push_back(key);
    const HashMap map(distinct_count, GetStream());
    const FreeList pool(distinct_count, GetStream());
    const Array<int32_t> claimed = Zeros<int32_t>({static_cast<int32_t>(keys.size())}, GetStream());

    Launch(
        collections_test::ClaimTiles,
        {static_cast<uint32_t>(keys.size()), 1, 1},
        {map.GetId(), pool.GetId(), Array<uint64_t>(keys, GetStream()), claimed},
        GetStream()
    );

    std::vector<int32_t> slots = FindValues(map, SpreadKeys(distinct_count));
    std::sort(slots.begin(), slots.end());
    const std::vector<int32_t> flags = claimed.List(GetStream());
    EXPECT_EQ(slots, CountUp(distinct_count));
    EXPECT_EQ(std::accumulate(flags.begin(), flags.end(), 0), distinct_count);
    EXPECT_EQ(pool.GetFreeCount(GetStream()), 0);
}

TEST_F(COLLECTIONS_hash_map, rejects_negative_capacities_and_mismatched_values)
{
    HashMap map(4, GetStream());
    const Array<uint64_t> keys(SpreadKeys(3), GetStream());

    EXPECT_THROW(HashMap(-1, GetStream()), ArgumentError);
    EXPECT_THROW(map.Insert(keys, Zeros<int32_t>({2}, GetStream()), GetStream()), ArgumentError);
}

TEST_F(COLLECTIONS_hash_map, grows_together_with_its_copies)
{
    const std::vector<uint64_t> keys = SpreadKeys(key_count);
    HashMap map = FillMap(16, keys);
    HashMap copy = map;

    ASSERT_TRUE(map.Grow(GetStream()));
    EXPECT_EQ(copy.GetCapacity(), map.GetCapacity());
    copy.Clear(GetStream());
    map.Insert(
        Array<uint64_t>(keys, GetStream()),
        Array<int32_t>(CountUp(key_count), GetStream()),
        GetStream()
    );

    EXPECT_EQ(FindValues(copy, keys), CountUp(key_count));
}

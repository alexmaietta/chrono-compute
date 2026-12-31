// SPDX-License-Identifier: BSD-3-Clause

#include <algorithm>
#include <cstdint>
#include <numeric>
#include <vector>

#include <gtest/gtest.h>

#include "chrono_compute/collections/FreeList.h"
#include "chrono_compute/runtime/array/Array.h"
#include "chrono_compute/runtime/core/Error.h"
#include "chrono_compute/runtime/device/Capture.h"
#include "support/DeviceTest.h"

using namespace chrono_compute;

namespace {

constexpr int32_t capacity = 300;

std::vector<int32_t> CountUp(int32_t count)
{
    std::vector<int32_t> values(static_cast<size_t>(count));
    std::iota(values.begin(), values.end(), 0);
    return values;
}

class COLLECTIONS_free_list : public DeviceTest {
  protected:
    static Array<int32_t> Acquire(FreeList& list, int32_t count)
    {
        const Array<int32_t> indices = Empty<int32_t>({count}, GetDevice());
        list.Acquire(indices, GetStream());
        return indices;
    }

    static std::vector<int32_t> ListSorted(const Array<int32_t>& indices)
    {
        std::vector<int32_t> values = indices.List(GetStream());
        std::sort(values.begin(), values.end());
        return values;
    }
};

}  // namespace

TEST_F(COLLECTIONS_free_list, hands_out_each_index_once_and_reuses_released_ones)
{
    FreeList list(capacity, GetStream());

    const Array<int32_t> first = Acquire(list, capacity);
    EXPECT_EQ(ListSorted(first), CountUp(capacity));
    EXPECT_EQ(list.GetUsedCount(GetStream()), capacity);

    list.Release(first, GetStream());
    EXPECT_EQ(list.GetFreeCount(GetStream()), capacity);
    EXPECT_EQ(ListSorted(Acquire(list, capacity)), CountUp(capacity));
}

TEST_F(COLLECTIONS_free_list, hands_out_the_lowest_indices_first)
{
    FreeList list(capacity, GetStream());

    EXPECT_EQ(ListSorted(Acquire(list, 10)), CountUp(10));
}

TEST_F(COLLECTIONS_free_list, grows_with_unused_indices_after_running_out)
{
    constexpr int32_t missing_count = 200;
    FreeList list(capacity, GetStream());
    const std::vector<int32_t> acquired = Acquire(list, capacity + missing_count).List(GetStream());
    EXPECT_EQ(std::count(acquired.begin(), acquired.end(), -1), missing_count);
    EXPECT_EQ(list.GetFailedAcquireCount(GetStream()), missing_count);

    ASSERT_TRUE(list.Grow(GetStream()));
    EXPECT_EQ(list.GetCapacity(), capacity + missing_count);
    std::vector<int32_t> added = CountUp(capacity + missing_count);
    added.erase(added.begin(), added.begin() + capacity);
    EXPECT_EQ(ListSorted(Acquire(list, missing_count)), added);
    EXPECT_FALSE(list.Grow(GetStream()));
}

TEST_F(COLLECTIONS_free_list, counts_releases_it_cannot_take)
{
    FreeList list(4, GetStream());
    Acquire(list, 1);

    list.Release(Array<int32_t>({0, 9, -1}, GetStream()), GetStream());
    list.Release(Array<int32_t>({0}, GetStream()), GetStream());

    EXPECT_EQ(list.GetFailedReleaseCount(GetStream()), 2);
    EXPECT_EQ(list.GetFreeCount(GetStream()), 4);
}

TEST_F(COLLECTIONS_free_list, replays_captured_acquires_and_releases)
{
    FreeList list(capacity, GetStream());
    const Array<int32_t> indices = Empty<int32_t>({capacity}, GetDevice());

    CaptureBegin(GetStream());
    list.Acquire(indices, GetStream(), Array<int32_t>({7}, GetStream()));
    const Graph graph = CaptureEnd(GetStream());
    CaptureLaunch(graph, GetStream());
    CaptureLaunch(graph, GetStream());

    EXPECT_EQ(list.GetUsedCount(GetStream()), 14);
}

TEST_F(COLLECTIONS_free_list, rejects_negative_capacities)
{
    EXPECT_THROW(FreeList(-1, GetStream()), ArgumentError);
}

TEST_F(COLLECTIONS_free_list, grows_together_with_its_copies)
{
    FreeList list(1, GetStream());
    const FreeList copy = list;
    Acquire(list, capacity);

    ASSERT_TRUE(list.Grow(GetStream()));

    EXPECT_EQ(copy.GetCapacity(), list.GetCapacity());
    EXPECT_EQ(copy.GetUsedCount(GetStream()), 1);
}

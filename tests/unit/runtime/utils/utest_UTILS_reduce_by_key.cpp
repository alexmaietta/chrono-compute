// SPDX-License-Identifier: BSD-3-Clause

#include <algorithm>
#include <cstdint>
#include <random>
#include <vector>

#include <gtest/gtest.h>

#include "chrono_compute/runtime/array/Array.h"
#include "chrono_compute/runtime/core/Error.h"
#include "chrono_compute/runtime/device/Capture.h"
#include "chrono_compute/runtime/types/Vector.h"
#include "chrono_compute/runtime/utils/ReduceByKey.h"
#include "support/DeviceTest.h"

using namespace chrono_compute;

namespace {

constexpr int32_t several_tiles = 10000;

template <typename T>
struct KeyedValues {
    std::vector<int32_t> keys;
    std::vector<T> values;
};

KeyedValues<int32_t> DrawItems(int32_t count)
{
    constexpr uint32_t mean_run = 40;
    std::mt19937 generator(9);
    KeyedValues<int32_t> items;
    int32_t key = 0;
    for (int32_t i = 0; i < count; ++i)
    {
        key += generator() % mean_run == 0 ? 1 : 0;
        items.keys.push_back(key);
        items.values.push_back(static_cast<int32_t>(generator() % 2001) - 1000);
    }
    return items;
}

template <typename Combine>
KeyedValues<int32_t> ReduceOnHost(const KeyedValues<int32_t>& items, const Combine& combine)
{
    KeyedValues<int32_t> reduced;
    for (size_t i = 0; i < items.keys.size(); ++i)
    {
        if (i > 0 && items.keys[i] == items.keys[i - 1])
        {
            reduced.values.back() = combine(reduced.values.back(), items.values[i]);
            continue;
        }
        reduced.keys.push_back(items.keys[i]);
        reduced.values.push_back(items.values[i]);
    }
    return reduced;
}

class UTILS_reduce_by_key : public DeviceTest {
  protected:
    template <typename T>
    static KeyedValues<T> Reduce(
        const KeyedValues<T>& items,
        utils::ReduceOperation operation = utils::ReduceOperation::Add
    )
    {
        const int32_t count = static_cast<int32_t>(items.keys.size());
        const Array<int32_t> keys = Zeros<int32_t>({count}, GetStream());
        const Array<T> values = Zeros<T>({count}, GetStream());
        const int32_t reduced_count = utils::ReduceByKey(
            {Array<int32_t>(items.keys, GetStream()), Array<T>(items.values, GetStream())},
            {keys, values},
            GetStream(),
            operation
        );

        KeyedValues<T> reduced = {keys.List(GetStream()), values.List(GetStream())};
        reduced.keys.resize(static_cast<size_t>(reduced_count));
        reduced.values.resize(static_cast<size_t>(reduced_count));
        return reduced;
    }

    template <typename Combine>
    static void ExpectHostResult(utils::ReduceOperation operation, const Combine& combine)
    {
        const KeyedValues<int32_t> items = DrawItems(several_tiles);
        const KeyedValues<int32_t> expected = ReduceOnHost(items, combine);
        const KeyedValues<int32_t> actual = Reduce(items, operation);
        EXPECT_EQ(actual.keys, expected.keys);
        EXPECT_EQ(actual.values, expected.values);
    }
};

}  // namespace

TEST_F(UTILS_reduce_by_key, matches_the_host_for_every_operation)
{
    ExpectHostResult(utils::ReduceOperation::Add, [](int32_t a, int32_t b) { return a + b; });
    ExpectHostResult(utils::ReduceOperation::Min, [](int32_t a, int32_t b) {
        return std::min(a, b);
    });
    ExpectHostResult(utils::ReduceOperation::Max, [](int32_t a, int32_t b) {
        return std::max(a, b);
    });
}

TEST_F(UTILS_reduce_by_key, sums_vectors)
{
    const KeyedValues<Vec3> reduced = Reduce<Vec3>({{4, 4, 2}, {{1, 2, 3}, {4, 5, 6}, {7, 8, 9}}});

    ASSERT_EQ(reduced.keys, (std::vector<int32_t>{4, 2}));
    EXPECT_EQ(reduced.values[0].x, 5.0f);
    EXPECT_EQ(reduced.values[0].z, 9.0f);
    EXPECT_EQ(reduced.values[1].y, 8.0f);
}

TEST_F(UTILS_reduce_by_key, gives_the_same_float_bits_every_run)
{
    KeyedValues<float> items = {std::vector<int32_t>(several_tiles, 1), {}};
    for (int32_t i = 0; i < several_tiles; ++i)
        items.values.push_back(1.0f / static_cast<float>(i + 1));

    EXPECT_EQ(Reduce(items).values, Reduce(items).values);
}

TEST_F(UTILS_reduce_by_key, replays_with_a_count_that_changed_on_the_device)
{
    const Stream stream = GetStream();
    const Array<int32_t> keys({1, 1, 2, 2}, stream);
    const Array<int32_t> values({1, 2, 3, 4}, stream);
    Array<int32_t> item_count({1}, stream);
    const Array<int32_t> reduced_keys = Zeros<int32_t>({4}, stream);
    const Array<int32_t> reduced_values = Zeros<int32_t>({4}, stream);
    const Array<int32_t> reduced_count = Zeros<int32_t>({1}, stream);

    CaptureBegin(stream);
    utils::ReduceByKey(
        {keys, values},
        {reduced_keys, reduced_values},
        reduced_count,
        stream,
        utils::ReduceOperation::Add,
        item_count
    );
    const Graph graph = CaptureEnd(stream);
    item_count.Fill(3, stream);
    CaptureLaunch(graph, stream);

    EXPECT_EQ(reduced_count.List(stream)[0], 2);
    EXPECT_EQ(reduced_values.List(stream)[0], 3);
    EXPECT_EQ(reduced_values.List(stream)[1], 3);
}

TEST_F(UTILS_reduce_by_key, rejects_values_that_do_not_match_the_keys)
{
    const Array<int32_t> keys({1, 1}, GetStream());
    const Array<int32_t> values({1}, GetStream());

    EXPECT_THROW(utils::ReduceByKey({keys, values}, {keys, values}, GetStream()), ArgumentError);
}

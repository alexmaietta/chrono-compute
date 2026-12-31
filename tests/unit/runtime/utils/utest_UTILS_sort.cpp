// SPDX-License-Identifier: BSD-3-Clause

#include <algorithm>
#include <cstdint>
#include <limits>
#include <numeric>
#include <optional>
#include <random>
#include <type_traits>
#include <vector>

#include <gtest/gtest.h>

#include "chrono_compute/runtime/array/Array.h"
#include "chrono_compute/runtime/core/Error.h"
#include "chrono_compute/runtime/device/Capture.h"
#include "chrono_compute/runtime/utils/Sort.h"
#include "support/DeviceTest.h"

using namespace chrono_compute;

namespace {

using UTILS_sort = DeviceTest;

constexpr int32_t several_tiles = 10000;

template <typename Key>
std::vector<Key> DrawKeys(int32_t count)
{
    using Integer = std::conditional_t<sizeof(Key) == 8, int64_t, int32_t>;
    std::mt19937_64 generator(7);

    std::vector<Key> keys;
    for (int32_t i = 0; i < count; ++i)
        keys.push_back(static_cast<Key>(static_cast<Integer>(generator())));
    return keys;
}

template <typename Key, typename Value>
struct Pairs {
    std::vector<Key> keys;
    std::vector<Value> values;
};

template <typename Key, typename Value, typename Project>
Pairs<Key, Value> SortOnHost(const std::vector<Key>& keys, const Project& project)
{
    std::vector<Value> order(keys.size());
    std::iota(order.begin(), order.end(), Value(0));
    std::stable_sort(order.begin(), order.end(), [&](Value a, Value b) {
        return project(keys[static_cast<size_t>(a)]) < project(keys[static_cast<size_t>(b)]);
    });

    Pairs<Key, Value> sorted = {{}, order};
    for (Value item : order)
        sorted.keys.push_back(keys[static_cast<size_t>(item)]);
    return sorted;
}

template <typename T>
Array<T> UploadWithScratch(std::vector<T> values, const Stream& stream)
{
    values.resize(2 * values.size());
    return Array<T>(values, stream);
}

template <typename T>
std::vector<T> ListFirstHalf(const Array<T>& array, const Stream& stream)
{
    std::vector<T> values = array.List(stream);
    values.resize(values.size() / 2);
    return values;
}

template <typename Value, typename Key>
Pairs<Key, Value> SortOnDevice(
    const std::vector<Key>& keys,
    const Stream& stream,
    int32_t begin_bit = 0,
    std::optional<int32_t> end_bit = std::nullopt
)
{
    std::vector<Value> order(keys.size());
    std::iota(order.begin(), order.end(), Value(0));
    const Array<Key> key_array = UploadWithScratch(keys, stream);
    const Array<Value> value_array = UploadWithScratch(order, stream);

    utils::RadixSortPairs(
        key_array, value_array, static_cast<int32_t>(keys.size()), stream, begin_bit, end_bit
    );
    return {ListFirstHalf(key_array, stream), ListFirstHalf(value_array, stream)};
}

template <typename Value, typename Key>
void ExpectSorted(const std::vector<Key>& keys, const Stream& stream)
{
    const auto expected = SortOnHost<Key, Value>(keys, [](Key key) { return key; });
    const auto actual = SortOnDevice<Value>(keys, stream);

    EXPECT_EQ(actual.keys, expected.keys);
    EXPECT_EQ(actual.values, expected.values);
}

struct Segment {
    int32_t start;
    int32_t end;
};

template <typename Key, typename Value>
Pairs<Key, Value> SortSegmentsOnHost(Pairs<Key, Value> pairs, const std::vector<Segment>& segments)
{
    for (const Segment& segment : segments)
    {
        std::vector<int32_t> order(static_cast<size_t>(segment.end - segment.start));
        std::iota(order.begin(), order.end(), segment.start);
        std::stable_sort(order.begin(), order.end(), [&](int32_t a, int32_t b) {
            return pairs.keys[static_cast<size_t>(a)] < pairs.keys[static_cast<size_t>(b)];
        });

        Pairs<Key, Value> sorted;
        for (int32_t item : order)
        {
            sorted.keys.push_back(pairs.keys[static_cast<size_t>(item)]);
            sorted.values.push_back(pairs.values[static_cast<size_t>(item)]);
        }
        std::copy(sorted.keys.begin(), sorted.keys.end(), pairs.keys.begin() + segment.start);
        std::copy(sorted.values.begin(), sorted.values.end(), pairs.values.begin() + segment.start);
    }
    return pairs;
}

template <typename Key>
Pairs<Key, int32_t> SortSegmentsOnDevice(
    const std::vector<Key>& keys,
    const std::vector<Segment>& segments,
    const Stream& stream
)
{
    std::vector<int32_t> order(keys.size());
    std::iota(order.begin(), order.end(), 0);
    const Array<Key> key_array = UploadWithScratch(keys, stream);
    const Array<int32_t> value_array = UploadWithScratch(order, stream);

    std::vector<int32_t> starts;
    std::vector<int32_t> ends;
    for (const Segment& segment : segments)
    {
        starts.push_back(segment.start);
        ends.push_back(segment.end);
    }

    utils::SegmentedSortPairs(
        key_array,
        value_array,
        static_cast<int32_t>(keys.size()),
        Array<int32_t>(starts, stream),
        stream,
        Array<int32_t>(ends, stream)
    );
    return {ListFirstHalf(key_array, stream), ListFirstHalf(value_array, stream)};
}

std::vector<int32_t> CountUp(int32_t count)
{
    std::vector<int32_t> values(static_cast<size_t>(count));
    std::iota(values.begin(), values.end(), 0);
    return values;
}

}  // namespace

TEST_F(UTILS_sort, orders_every_key_type)
{
    ExpectSorted<int32_t>(DrawKeys<uint32_t>(several_tiles), GetStream());
    ExpectSorted<int32_t>(DrawKeys<int32_t>(several_tiles), GetStream());
    ExpectSorted<int32_t>(DrawKeys<float>(several_tiles), GetStream());
    ExpectSorted<int32_t>(DrawKeys<uint64_t>(several_tiles), GetStream());
    ExpectSorted<int32_t>(DrawKeys<int64_t>(several_tiles), GetStream());
    ExpectSorted<int32_t>(DrawKeys<double>(several_tiles), GetStream());
}

TEST_F(UTILS_sort, moves_eight_byte_values)
{
    ExpectSorted<int64_t>(DrawKeys<int32_t>(several_tiles), GetStream());
}

TEST_F(UTILS_sort, orders_infinite_keys_and_single_items)
{
    constexpr float infinity = std::numeric_limits<float>::infinity();

    ExpectSorted<int32_t>(std::vector<float>{1.0f, infinity, -infinity, -2.0f, 0.0f}, GetStream());
    ExpectSorted<int32_t>(std::vector<float>{3.0f}, GetStream());
}

TEST_F(UTILS_sort, keeps_the_order_of_keys_that_match_in_the_sorted_bits)
{
    static constexpr int32_t begin_bit = 3;
    static constexpr int32_t end_bit = 20;
    const std::vector<uint32_t> keys = DrawKeys<uint32_t>(several_tiles);

    const auto expected = SortOnHost<uint32_t, int32_t>(keys, [](uint32_t key) {
        return (key >> begin_bit) & ((1u << (end_bit - begin_bit)) - 1u);
    });
    const auto actual = SortOnDevice<int32_t>(keys, GetStream(), begin_bit, end_bit);

    EXPECT_EQ(actual.keys, expected.keys);
    EXPECT_EQ(actual.values, expected.values);
}

TEST_F(UTILS_sort, orders_more_tiles_than_a_block_has_threads)
{
    constexpr int32_t tile_size = 2048;
    constexpr int32_t tile_count = 300;
    static constexpr int32_t end_bit = 8;
    const std::vector<uint64_t> keys = DrawKeys<uint64_t>(tile_size * tile_count);

    const auto expected = SortOnHost<uint64_t, int32_t>(keys, [](uint64_t key) {
        return key & ((uint64_t(1) << end_bit) - 1u);
    });
    const auto actual = SortOnDevice<int32_t>(keys, GetStream(), 0, end_bit);

    EXPECT_EQ(actual.keys, expected.keys);
    EXPECT_EQ(actual.values, expected.values);
}

TEST_F(UTILS_sort, leaves_pairs_alone_without_items_or_segments)
{
    const Array<int32_t> empty = Zeros<int32_t>({0}, GetStream());
    const Array<int32_t> keys = UploadWithScratch(std::vector<int32_t>{2, 1}, GetStream());
    const Array<int32_t> values = UploadWithScratch(std::vector<int32_t>{0, 1}, GetStream());
    const Array<int32_t> one_start(std::vector<int32_t>{0}, GetStream());

    utils::RadixSortPairs(empty, empty, 0, GetStream());
    utils::SegmentedSortPairs(empty, empty, 0, empty, GetStream());
    utils::SegmentedSortPairs(keys, values, 2, one_start, GetStream());

    EXPECT_EQ(ListFirstHalf(keys, GetStream()), (std::vector<int32_t>{2, 1}));
    EXPECT_EQ(ListFirstHalf(values, GetStream()), (std::vector<int32_t>{0, 1}));
}

TEST_F(UTILS_sort, replays_a_captured_sort_like_an_eager_one)
{
    const Stream stream(GetDevice());
    const std::vector<uint64_t> keys = DrawKeys<uint64_t>(several_tiles);
    const Array<uint64_t> key_array = UploadWithScratch(keys, stream);
    const Array<int32_t> value_array = UploadWithScratch(CountUp(several_tiles), stream);

    CaptureBegin(stream);
    utils::RadixSortPairs(key_array, value_array, several_tiles, stream);
    const Graph graph = CaptureEnd(stream);
    CaptureLaunch(graph, stream);

    const auto expected = SortOnDevice<int32_t>(keys, stream);
    EXPECT_EQ(ListFirstHalf(key_array, stream), expected.keys);
    EXPECT_EQ(ListFirstHalf(value_array, stream), expected.values);
}

TEST_F(UTILS_sort, replays_with_a_count_that_changed_on_the_device)
{
    const Stream stream = GetStream();
    const std::vector<uint32_t> host_keys = DrawKeys<uint32_t>(several_tiles);
    std::vector<uint32_t> key_pairs = host_keys;
    key_pairs.resize(2 * several_tiles);
    Array<uint32_t> keys(key_pairs, stream);
    const Array<int32_t> values = Zeros<int32_t>({2 * several_tiles}, stream);
    Array<int32_t> count({0}, stream);

    CaptureBegin(stream);
    utils::RadixSortPairs(keys, values, count, stream);
    const Graph graph = CaptureEnd(stream);
    CaptureLaunch(graph, stream);
    EXPECT_EQ(ListFirstHalf(values, stream), std::vector<int32_t>(several_tiles, 0));
    keys.Assign(key_pairs, stream);
    constexpr int32_t live_count = several_tiles / 2 + 1;
    count.Fill(live_count, stream);
    CaptureLaunch(graph, stream);

    std::vector<uint32_t> expected(host_keys.begin(), host_keys.begin() + live_count);
    std::sort(expected.begin(), expected.end());
    std::vector<uint32_t> actual = keys.List(stream);
    actual.resize(expected.size());
    EXPECT_EQ(actual, expected);
}

TEST_F(UTILS_sort, rejects_small_arrays_unsupported_types_and_bad_bit_ranges)
{
    const Array<uint32_t> keys = Zeros<uint32_t>({8}, GetStream());
    const Array<Vec3> vectors = Zeros<Vec3>({8}, GetStream());

    EXPECT_THROW(utils::RadixSortPairs(keys, keys, 5, GetStream()), ArgumentError);
    EXPECT_THROW(utils::RadixSortPairs(keys, keys, -1, GetStream()), ArgumentError);
    EXPECT_THROW(utils::RadixSortPairs(vectors, keys, 4, GetStream()), ArgumentError);
    EXPECT_THROW(utils::RadixSortPairs(keys, vectors, 4, GetStream()), ArgumentError);
    EXPECT_THROW(utils::RadixSortPairs(keys, keys, 4, GetStream(), 8, 4), ArgumentError);
    EXPECT_THROW(utils::RadixSortPairs(keys, keys, 4, GetStream(), 0, 33), ArgumentError);
}

TEST_F(UTILS_sort, rejects_strided_keys_and_segment_indices)
{
    const Array<uint32_t> keys = Zeros<uint32_t>({16}, GetStream());
    const AnyArray& untyped = keys;
    const AnyArray every_other_key = untyped[{ArraySlice{0, std::nullopt, 2}}];
    const Array<int32_t> starts = Zeros<int32_t>({4}, GetStream());
    const AnyArray& untyped_starts = starts;
    const AnyArray every_other_start = untyped_starts[{ArraySlice{0, std::nullopt, 2}}];

    EXPECT_THROW(utils::RadixSortPairs(every_other_key, keys, 4, GetStream()), ArgumentError);
    EXPECT_THROW(
        utils::SegmentedSortPairs(keys, keys, 4, every_other_start, GetStream()), ArgumentError
    );
}

TEST_F(UTILS_sort, sorts_each_segment_and_leaves_the_items_between_them)
{
    constexpr int32_t distinct_keys = 50;
    std::vector<uint32_t> keys = DrawKeys<uint32_t>(several_tiles);
    for (uint32_t& key : keys)
        key %= distinct_keys;
    const std::vector<Segment> segments = {
        {9000, 9990}, {0, 4500}, {4500, 4500}, {4600, 8999}, {9990, several_tiles}
    };

    const Pairs<uint32_t, int32_t> unsorted = {keys, CountUp(several_tiles)};
    const auto expected = SortSegmentsOnHost(unsorted, segments);
    const auto actual = SortSegmentsOnDevice(keys, segments, GetStream());

    EXPECT_EQ(actual.keys, expected.keys);
    EXPECT_EQ(actual.values, expected.values);
}

TEST_F(UTILS_sort, takes_adjacent_start_indices_as_segment_offsets)
{
    const Array<float> keys =
        UploadWithScratch(std::vector<float>{3.0f, 1.0f, 4.0f, 2.0f}, GetStream());
    const Array<int32_t> values =
        UploadWithScratch(std::vector<int32_t>{30, 10, 40, 20}, GetStream());
    const Array<int32_t> offsets(std::vector<int32_t>{0, 2, 4}, GetStream());

    utils::SegmentedSortPairs(keys, values, 4, offsets, GetStream());

    EXPECT_EQ(ListFirstHalf(keys, GetStream()), (std::vector<float>{1.0f, 3.0f, 2.0f, 4.0f}));
    EXPECT_EQ(ListFirstHalf(values, GetStream()), (std::vector<int32_t>{10, 30, 20, 40}));
}

TEST_F(UTILS_sort, replays_a_captured_segmented_sort_like_an_eager_one)
{
    const Stream stream(GetDevice());
    const std::vector<float> keys = DrawKeys<float>(several_tiles);
    const std::vector<Segment> segments = {{0, 4000}, {4000, several_tiles}};
    const Array<float> key_array = UploadWithScratch(keys, stream);
    const Array<int32_t> value_array = UploadWithScratch(CountUp(several_tiles), stream);
    const Array<int32_t> starts(std::vector<int32_t>{0, 4000}, stream);
    const Array<int32_t> ends(std::vector<int32_t>{4000, several_tiles}, stream);

    CaptureBegin(stream);
    utils::SegmentedSortPairs(key_array, value_array, several_tiles, starts, stream, ends);
    const Graph graph = CaptureEnd(stream);
    CaptureLaunch(graph, stream);

    const auto expected = SortSegmentsOnDevice(keys, segments, stream);
    EXPECT_EQ(ListFirstHalf(key_array, stream), expected.keys);
    EXPECT_EQ(ListFirstHalf(value_array, stream), expected.values);
}

TEST_F(UTILS_sort, sorts_segments_below_a_count_that_changed_on_the_device)
{
    const Stream stream = GetStream();
    constexpr int32_t live_count = 6000;
    const std::vector<float> host_keys = DrawKeys<float>(several_tiles);
    const Array<float> keys = UploadWithScratch(host_keys, stream);
    const Array<int32_t> values = UploadWithScratch(CountUp(several_tiles), stream);
    const Array<int32_t> starts(std::vector<int32_t>{0, 2500, 5000}, stream);
    const Array<int32_t> ends(std::vector<int32_t>{2400, 5000, several_tiles}, stream);
    Array<int32_t> count({0}, stream);

    CaptureBegin(stream);
    utils::SegmentedSortPairs(keys, values, count, starts, stream, ends);
    const Graph graph = CaptureEnd(stream);
    CaptureLaunch(graph, stream);
    EXPECT_EQ(ListFirstHalf(values, stream), CountUp(several_tiles));

    count.Fill(live_count, stream);
    CaptureLaunch(graph, stream);

    const Pairs<float, int32_t> unsorted = {host_keys, CountUp(several_tiles)};
    const auto expected = SortSegmentsOnHost(unsorted, {{0, 2400}, {2500, 5000}});
    EXPECT_EQ(ListFirstHalf(keys, stream), expected.keys);
    EXPECT_EQ(ListFirstHalf(values, stream), expected.values);
}

TEST_F(UTILS_sort, rejects_segment_indices_that_are_not_int32_lists)
{
    const Array<uint32_t> keys = Zeros<uint32_t>({8}, GetStream());
    const Array<int32_t> starts = Zeros<int32_t>({2}, GetStream());
    const Array<int32_t> three_ends = Zeros<int32_t>({3}, GetStream());
    const Array<uint32_t> unsigned_starts = Zeros<uint32_t>({2}, GetStream());

    EXPECT_THROW(
        utils::SegmentedSortPairs(keys, keys, 4, starts, GetStream(), three_ends), ArgumentError
    );
    EXPECT_THROW(
        utils::SegmentedSortPairs(keys, keys, 4, unsigned_starts, GetStream()), ArgumentError
    );
    EXPECT_THROW(utils::SegmentedSortPairs(keys, keys, 5, starts, GetStream()), ArgumentError);
}

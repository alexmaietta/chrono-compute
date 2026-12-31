// SPDX-License-Identifier: BSD-3-Clause

#include <cstdint>
#include <optional>
#include <random>
#include <vector>

#include <gtest/gtest.h>

#include "chrono_compute/runtime/array/Array.h"
#include "chrono_compute/runtime/core/Error.h"
#include "chrono_compute/runtime/device/Capture.h"
#include "chrono_compute/runtime/utils/RunLength.h"
#include "support/DeviceTest.h"

using namespace chrono_compute;

namespace {

using UTILS_run_length = DeviceTest;

template <typename T>
struct Runs {
    std::vector<T> values;
    std::vector<int32_t> lengths;
};

template <typename T>
std::vector<T> DrawRuns(int32_t count)
{
    constexpr int32_t longest_run = 12;
    std::mt19937 generator(11);
    std::uniform_int_distribution<int32_t> run_length(1, longest_run);

    std::vector<T> values;
    for (T value = 0; static_cast<int32_t>(values.size()) < count; ++value)
        values.insert(values.end(), static_cast<size_t>(run_length(generator)), value % 3);
    values.resize(static_cast<size_t>(count));
    return values;
}

template <typename T>
Runs<T> EncodeOnHost(const std::vector<T>& values)
{
    Runs<T> runs;
    for (size_t item = 0; item < values.size(); ++item)
    {
        if (item == 0 || values[item] != values[item - 1])
        {
            runs.values.push_back(values[item]);
            runs.lengths.push_back(0);
        }
        ++runs.lengths.back();
    }
    return runs;
}

template <typename T>
Runs<T> ListRuns(
    const Array<T>& run_values,
    const Array<int32_t>& run_lengths,
    int32_t run_count,
    const Stream& stream
)
{
    std::vector<T> values = run_values.List(stream);
    std::vector<int32_t> lengths = run_lengths.List(stream);
    values.resize(static_cast<size_t>(run_count));
    lengths.resize(static_cast<size_t>(run_count));
    return {values, lengths};
}

}  // namespace

TEST_F(UTILS_run_length, encodes_runs_across_several_tiles)
{
    constexpr int32_t several_tiles = 10000;
    const std::vector<int32_t> values = DrawRuns<int32_t>(several_tiles);
    const Runs<int32_t> expected = EncodeOnHost(values);

    const Array<int32_t> run_values = Zeros<int32_t>({several_tiles}, GetStream());
    const Array<int32_t> run_lengths = Zeros<int32_t>({several_tiles}, GetStream());
    const Array<int32_t> run_count = Zeros<int32_t>({1}, GetStream());
    utils::RunlengthEncode(
        Array<int32_t>(values, GetStream()), run_values, run_lengths, run_count, GetStream()
    );

    const int32_t count = run_count.List(GetStream())[0];
    const Runs<int32_t> actual = ListRuns(run_values, run_lengths, count, GetStream());
    EXPECT_EQ(actual.values, expected.values);
    EXPECT_EQ(actual.lengths, expected.lengths);
}

TEST_F(UTILS_run_length, returns_the_count_of_a_prefix_of_wide_values)
{
    const std::vector<uint64_t> values = {1ull << 40, 1ull << 40, 7, 7, 7, 1ull << 40, 9};
    const Array<uint64_t> run_values = Zeros<uint64_t>({7}, GetStream());
    const Array<int32_t> run_lengths = Zeros<int32_t>({7}, GetStream());

    const int32_t count = utils::RunlengthEncode(
        Array<uint64_t>(values, GetStream()), run_values, run_lengths, GetStream(), 6
    );

    const Runs<uint64_t> actual = ListRuns(run_values, run_lengths, count, GetStream());
    EXPECT_EQ(actual.values, (std::vector<uint64_t>{1ull << 40, 7, 1ull << 40}));
    EXPECT_EQ(actual.lengths, (std::vector<int32_t>{2, 3, 1}));
}

TEST_F(UTILS_run_length, keeps_the_first_of_each_run_up_to_a_count_on_the_device)
{
    const Array<int32_t> values({4, 4, 7, 4, 9}, GetStream());
    const Array<int32_t> unique = Zeros<int32_t>({5}, GetStream());

    const int32_t count =
        utils::UniqueConsecutive(values, unique, GetStream(), Array<int32_t>({4}, GetStream()));

    EXPECT_EQ(count, 3);
    EXPECT_EQ(unique.List(GetStream()), (std::vector<int32_t>{4, 7, 4, 0, 0}));
}

TEST_F(UTILS_run_length, replays_a_captured_encoding_like_an_eager_one)
{
    constexpr int32_t several_tiles = 10000;
    const Stream stream(GetDevice());
    const Array<int32_t> values(DrawRuns<int32_t>(several_tiles), stream);
    const Array<int32_t> eager_values = Zeros<int32_t>({several_tiles}, stream);
    const Array<int32_t> eager_lengths = Zeros<int32_t>({several_tiles}, stream);
    const Array<int32_t> eager_count = Zeros<int32_t>({1}, stream);
    const Array<int32_t> replayed_values = Zeros<int32_t>({several_tiles}, stream);
    const Array<int32_t> replayed_lengths = Zeros<int32_t>({several_tiles}, stream);
    const Array<int32_t> replayed_count = Zeros<int32_t>({1}, stream);
    utils::RunlengthEncode(values, eager_values, eager_lengths, eager_count, stream);

    CaptureBegin(stream);
    utils::RunlengthEncode(values, replayed_values, replayed_lengths, replayed_count, stream);
    const Graph graph = CaptureEnd(stream);
    CaptureLaunch(graph, stream);

    EXPECT_EQ(replayed_count.List(stream), eager_count.List(stream));
    EXPECT_EQ(replayed_values.List(stream), eager_values.List(stream));
    EXPECT_EQ(replayed_lengths.List(stream), eager_lengths.List(stream));
}

TEST_F(UTILS_run_length, encodes_a_strided_view)
{
    const Array<int32_t> values({1, 0, 1, 0, 2, 0}, GetStream());
    const AnyArray& untyped = values;
    const Array<int32_t> run_values = Zeros<int32_t>({3}, GetStream());
    const Array<int32_t> run_lengths = Zeros<int32_t>({3}, GetStream());

    const int32_t count = utils::RunlengthEncode(
        untyped[{ArraySlice{0, std::nullopt, 2}}], run_values, run_lengths, GetStream()
    );

    const Runs<int32_t> actual = ListRuns(run_values, run_lengths, count, GetStream());
    EXPECT_EQ(actual.values, (std::vector<int32_t>{1, 2}));
    EXPECT_EQ(actual.lengths, (std::vector<int32_t>{2, 1}));
}

TEST_F(UTILS_run_length, counts_no_runs_in_no_values)
{
    const Array<int32_t> empty = Zeros<int32_t>({0}, GetStream());

    EXPECT_EQ(utils::RunlengthEncode(empty, empty, empty, GetStream()), 0);
}

TEST_F(UTILS_run_length, rejects_unsupported_dtypes_and_short_outputs)
{
    const Array<int32_t> values = Zeros<int32_t>({4}, GetStream());
    const Array<int32_t> short_values = Zeros<int32_t>({3}, GetStream());
    const Array<float> floats = Zeros<float>({4}, GetStream());
    const Array<uint32_t> unsigned_values = Zeros<uint32_t>({4}, GetStream());

    EXPECT_THROW(utils::RunlengthEncode(floats, floats, values, GetStream()), ArgumentError);
    EXPECT_THROW(
        utils::RunlengthEncode(values, unsigned_values, values, GetStream()), ArgumentError
    );
    EXPECT_THROW(utils::RunlengthEncode(values, values, floats, GetStream()), ArgumentError);
    EXPECT_THROW(utils::RunlengthEncode(values, short_values, values, GetStream()), ArgumentError);
    EXPECT_THROW(utils::RunlengthEncode(values, values, values, GetStream(), 5), ArgumentError);
}

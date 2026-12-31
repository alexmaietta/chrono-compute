// SPDX-License-Identifier: BSD-3-Clause

#include <cstdint>
#include <numeric>
#include <random>
#include <vector>

#include <gtest/gtest.h>

#include "chrono_compute/runtime/array/Array.h"
#include "chrono_compute/runtime/core/Error.h"
#include "chrono_compute/runtime/device/Capture.h"
#include "chrono_compute/runtime/types/Vector.h"
#include "chrono_compute/runtime/utils/Select.h"
#include "support/DeviceTest.h"

using namespace chrono_compute;

namespace {

constexpr int32_t several_tiles = 10000;

std::vector<int32_t> DrawFlags(int32_t count)
{
    std::mt19937 generator(3);
    std::vector<int32_t> flags;
    for (int32_t i = 0; i < count; ++i)
        flags.push_back(static_cast<int32_t>(generator() % 3) - 1);
    return flags;
}

class UTILS_select : public DeviceTest {
  protected:
    template <typename T>
    static std::vector<T> ListFirst(const Array<T>& array, int32_t count)
    {
        std::vector<T> values = array.List(GetStream());
        values.resize(static_cast<size_t>(count));
        return values;
    }
};

}  // namespace

TEST_F(UTILS_select, keeps_flagged_items_in_order)
{
    const std::vector<int32_t> flags = DrawFlags(several_tiles);
    std::vector<int32_t> indices;
    std::vector<int32_t> rest;
    for (int32_t i = 0; i < several_tiles; ++i)
        (flags[static_cast<size_t>(i)] != 0 ? indices : rest).push_back(i);
    const Array<int32_t> flag_array(flags, GetStream());
    const Array<int32_t> found = Zeros<int32_t>({several_tiles}, GetStream());
    const Array<int32_t> parts = Zeros<int32_t>({several_tiles}, GetStream());

    const int32_t count = utils::SelectIndices(flag_array, found, GetStream());
    std::vector<int32_t> all(static_cast<size_t>(several_tiles));
    std::iota(all.begin(), all.end(), 0);
    const Array<int32_t> all_indices(all, GetStream());
    const int32_t split = utils::Partition(all_indices, flag_array, parts, GetStream());

    EXPECT_EQ(ListFirst(found, count), indices);
    EXPECT_EQ(split, count);
    indices.insert(indices.end(), rest.begin(), rest.end());
    EXPECT_EQ(parts.List(GetStream()), indices);
}

TEST_F(UTILS_select, copies_whole_vectors_and_reports_what_did_not_fit)
{
    const Array<Vec3> values({{1, 2, 3}, {4, 5, 6}, {7, 8, 9}}, GetStream());
    const Array<int32_t> flags({1, 0, 1}, GetStream());
    const Array<Vec3> small = Zeros<Vec3>({1}, GetStream());

    EXPECT_EQ(utils::Select(values, flags, small, GetStream()), 2);

    const Vec3 kept = small.List(GetStream())[0];
    EXPECT_EQ(kept.x, 1.0f);
    EXPECT_EQ(kept.z, 3.0f);
}

TEST_F(UTILS_select, keeps_the_same_items_of_several_arrays)
{
    const std::vector<int32_t> flags = DrawFlags(several_tiles);
    std::vector<int32_t> numbers(flags.size());
    std::iota(numbers.begin(), numbers.end(), 0);
    std::vector<Vec3> points;
    std::vector<int32_t> kept;
    for (const int32_t number : numbers)
    {
        points.push_back({static_cast<float>(number), 1.0f, 2.0f});
        if (flags[static_cast<size_t>(number)] != 0)
            kept.push_back(number);
    }

    const std::vector<AnyArray> selected = utils::Select(
        {Array<int32_t>(numbers, GetStream()), Array<Vec3>(points, GetStream())},
        Array<int32_t>(flags, GetStream()),
        GetStream()
    );

    ASSERT_EQ(selected.size(), 2u);
    EXPECT_EQ(Array<int32_t>(selected[0]).List(GetStream()), kept);
    const std::vector<Vec3> kept_points = Array<Vec3>(selected[1]).List(GetStream());
    ASSERT_EQ(kept_points.size(), kept.size());
    EXPECT_EQ(kept_points.back().x, static_cast<float>(kept.back()));
    EXPECT_EQ(kept_points.back().z, 2.0f);
}

TEST_F(UTILS_select, selects_nothing_from_several_arrays)
{
    const Array<int32_t> values({1, 2}, GetStream());
    const Array<int32_t> none = Zeros<int32_t>({2}, GetStream());
    const Array<int32_t> empty = Empty<int32_t>({0}, GetDevice());

    EXPECT_EQ(utils::Select({values, values}, none, GetStream())[1].GetSize(), 0u);
    EXPECT_EQ(utils::Select({empty, empty}, empty, GetStream())[1].GetSize(), 0u);
}

TEST_F(UTILS_select, replays_with_a_count_that_changed_on_the_device)
{
    const Stream stream = GetStream();
    const Array<int32_t> flags({1, 1, 1, 1}, stream);
    Array<int32_t> flag_count({1}, stream);
    const Array<int32_t> indices = Zeros<int32_t>({4}, stream);
    const Array<int32_t> selected_count = Zeros<int32_t>({1}, stream);

    CaptureBegin(stream);
    utils::SelectIndices(flags, indices, selected_count, stream, flag_count);
    const Graph graph = CaptureEnd(stream);
    flag_count.Fill(3, stream);
    CaptureLaunch(graph, stream);

    EXPECT_EQ(selected_count.List(stream)[0], 3);
    EXPECT_EQ(ListFirst(indices, 3), (std::vector<int32_t>{0, 1, 2}));
}

TEST_F(UTILS_select, replays_a_selection_from_several_arrays)
{
    const Stream stream = GetStream();
    const Array<int32_t> flags({1, 1, 0}, stream);
    const Array<int32_t> numbers({4, 5, 6}, stream);
    const Array<float> weights({0.5f, 1.5f, 2.5f}, stream);
    const Array<int32_t> kept_numbers = Zeros<int32_t>({3}, stream);
    const Array<float> kept_weights = Zeros<float>({3}, stream);
    const Array<int32_t> count = Zeros<int32_t>({1}, stream);
    const std::vector<AnyArray> values = {numbers, weights};
    const std::vector<AnyArray> selected = {kept_numbers, kept_weights};

    CaptureBegin(stream);
    utils::Select(values, flags, selected, count, stream);
    const Graph graph = CaptureEnd(stream);
    flags.Assign({0, 1, 1}, stream);
    CaptureLaunch(graph, stream);

    EXPECT_EQ(count.List(stream)[0], 2);
    EXPECT_EQ(ListFirst(kept_numbers, 2), (std::vector<int32_t>{5, 6}));
    EXPECT_EQ(kept_weights.List(stream), (std::vector<float>{1.5f, 2.5f, 0.0f}));
}

TEST_F(UTILS_select, rejects_selecting_in_place_and_float_flags)
{
    const Array<int32_t> values({1, 2}, GetStream());
    const Array<float> flags = Zeros<float>({2}, GetStream());

    EXPECT_THROW(utils::Select(values, values, values, GetStream()), ArgumentError);
    EXPECT_THROW(utils::SelectIndices(flags, values, GetStream()), ArgumentError);
}

TEST_F(UTILS_select, rejects_targets_that_do_not_pair_with_their_values)
{
    const Array<int32_t> first({1, 2}, GetStream());
    const Array<int32_t> second({3, 4}, GetStream());
    const Array<int32_t> target = Zeros<int32_t>({2}, GetStream());
    const Array<int32_t> count = Zeros<int32_t>({1}, GetStream());
    const std::vector<AnyArray> values = {first, second};
    const std::vector<AnyArray> too_few = {target};
    const std::vector<AnyArray> crossed = {second, target};

    EXPECT_THROW(utils::Select(values, first, too_few, count, GetStream()), ArgumentError);
    EXPECT_THROW(utils::Select(values, first, crossed, count, GetStream()), ArgumentError);
}

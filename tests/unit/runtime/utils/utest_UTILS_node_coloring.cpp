// SPDX-License-Identifier: BSD-3-Clause

#include <algorithm>
#include <cstdint>
#include <random>
#include <vector>

#include <gtest/gtest.h>

#include "chrono_compute/runtime/array/Array.h"
#include "chrono_compute/runtime/core/Error.h"
#include "chrono_compute/runtime/utils/NodeColoring.h"
#include "support/DeviceTest.h"

using namespace chrono_compute;
using chrono_compute::utils::NodeColoringAlgorithm;

namespace {

constexpr NodeColoringAlgorithm algorithms[] = {
    NodeColoringAlgorithm::Mcs,
    NodeColoringAlgorithm::Greedy
};

class UTILS_node_coloring : public DeviceTest {
  protected:
    Array<int32_t, 2> CreateEdges(const std::vector<int32_t>& ends) const
    {
        const AnyArray flat = Array<int32_t>(ends, GetStream());
        return Array<int32_t, 2>(flat.Reshape({static_cast<int32_t>(ends.size() / 2), 2}));
    }
};

std::vector<int32_t> DrawEdges(int32_t node_count, int32_t edge_count)
{
    std::mt19937 generator(5);
    std::uniform_int_distribution<int32_t> node(0, node_count - 1);
    std::uniform_int_distribution<int32_t> step(1, node_count - 1);
    std::vector<int32_t> ends;
    for (int32_t edge = 0; edge < edge_count; ++edge)
    {
        const int32_t first = node(generator);
        ends.insert(ends.end(), {first, (first + step(generator)) % node_count});
    }
    return ends;
}

int32_t CountConflicts(const std::vector<int32_t>& ends, const std::vector<int32_t>& colors)
{
    int32_t conflicts = 0;
    for (size_t end = 0; end < ends.size(); end += 2)
    {
        const size_t first = static_cast<size_t>(ends[end]);
        const size_t second = static_cast<size_t>(ends[end + 1]);
        conflicts += colors[first] == colors[second] ? 1 : 0;
    }
    return conflicts;
}

}  // namespace

TEST_F(UTILS_node_coloring, separates_the_ends_of_every_edge)
{
    constexpr int32_t node_count = 60;
    const std::vector<int32_t> ends = DrawEdges(node_count, 200);
    for (const NodeColoringAlgorithm algorithm : algorithms)
    {
        SCOPED_TRACE(static_cast<int>(algorithm));
        const Array<int32_t> colors = Zeros<int32_t>({node_count}, GetStream());
        const int32_t color_count =
            utils::ColorNodes(CreateEdges(ends), colors, GetStream(), algorithm);

        const std::vector<int32_t> listed = colors.List(GetStream());
        EXPECT_EQ(CountConflicts(ends, listed), 0);
        EXPECT_EQ(*std::max_element(listed.begin(), listed.end()) + 1, color_count);
    }
}

TEST_F(UTILS_node_coloring, picks_the_same_colors_on_every_run)
{
    constexpr int32_t node_count = 2000;
    const Array<int32_t, 2> edges = CreateEdges(DrawEdges(node_count, 8000));
    for (const NodeColoringAlgorithm algorithm : algorithms)
    {
        SCOPED_TRACE(static_cast<int>(algorithm));
        const auto pick_colors = [&] {
            const Array<int32_t> colors = Zeros<int32_t>({node_count}, GetStream());
            const int32_t color_count = utils::ColorNodes(edges, colors, GetStream(), algorithm);
            utils::BalanceNodeColors(edges, colors, color_count, 1.1f, GetStream());
            return colors.List(GetStream());
        };

        EXPECT_EQ(pick_colors(), pick_colors());
    }
}

TEST_F(UTILS_node_coloring, colors_a_path_with_two_colors)
{
    const Array<int32_t> colors = Zeros<int32_t>({5}, GetStream());

    const int32_t color_count =
        utils::ColorNodes(CreateEdges({0, 1, 1, 2, 2, 3, 3, 4}), colors, GetStream());

    EXPECT_EQ(color_count, 2);
}

TEST_F(UTILS_node_coloring, balancing_evens_out_the_colors)
{
    const std::vector<int32_t> ends = {0, 1};
    const Array<int32_t> colors(std::vector<int32_t>{0, 1, 0, 0, 0, 0}, GetStream());

    const float ratio = utils::BalanceNodeColors(CreateEdges(ends), colors, 2, 1.0f, GetStream());

    EXPECT_FLOAT_EQ(ratio, 1.0f);
    EXPECT_EQ(CountConflicts(ends, colors.List(GetStream())), 0);
}

TEST_F(UTILS_node_coloring, groups_nodes_by_color)
{
    const Array<int32_t> colors(std::vector<int32_t>{1, 0, 1, 2}, GetStream());

    const std::vector<AnyArray> groups = utils::GroupNodesByColor(colors, 4, GetStream());

    ASSERT_EQ(groups.size(), 4u);
    EXPECT_EQ(Array<int32_t>(groups[0]).List(GetStream()), (std::vector<int32_t>{1}));
    EXPECT_EQ(Array<int32_t>(groups[1]).List(GetStream()), (std::vector<int32_t>{0, 2}));
    EXPECT_EQ(Array<int32_t>(groups[2]).List(GetStream()), (std::vector<int32_t>{3}));
    EXPECT_EQ(groups[3].GetSize(), 0u);
}

TEST_F(UTILS_node_coloring, refuses_edges_it_cannot_color)
{
    const Array<int32_t> colors = Zeros<int32_t>({3}, GetStream());

    EXPECT_THROW(utils::ColorNodes(CreateEdges({1, 1}), colors, GetStream()), ArgumentError);
    EXPECT_THROW(utils::ColorNodes(CreateEdges({0, 3}), colors, GetStream()), ArgumentError);
}

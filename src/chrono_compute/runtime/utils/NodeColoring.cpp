// SPDX-License-Identifier: BSD-3-Clause

#include "chrono_compute/runtime/utils/NodeColoring.h"

#include <algorithm>
#include <cstddef>
#include <limits>
#include <numeric>
#include <queue>
#include <utility>

#include "chrono_compute/runtime/array/Array.h"
#include "chrono_compute/runtime/core/Error.h"
#include "chrono_compute/runtime/core/Logger.h"

namespace chrono_compute::utils {

namespace {

using Colors = std::vector<int32_t>;
using Nodes = std::vector<int32_t>;

constexpr int32_t no_color = -1;

void RequireNodeColors(const AnyArray& node_colors)
{
    if (node_colors.GetDtype() != dtype_for<int32_t> || node_colors.GetShape().size() != 1)
        throw ArgumentError("Node colors are a one-dimensional int32 array");
}

void RequireEdges(const AnyArray& edges)
{
    const bool holds_pairs = edges.GetDtype() == dtype_for<int32_t> &&
                             edges.GetShape().size() == 2 && edges.GetShape()[1] == 2;
    if (!holds_pairs)
        throw ArgumentError("Node edges are an int32 array of shape (edge_count, 2)");
}

class Adjacency {
  public:
    Adjacency(int32_t node_count, const std::vector<int32_t>& edges)
        : m_first_neighbors(static_cast<size_t>(node_count) + 1),
          m_neighbors(edges.size())
    {
        for (size_t end = 0; end < edges.size(); end += 2)
            RequireEdge(edges[end], edges[end + 1]);

        for (const int32_t node : edges)
            ++m_first_neighbors[static_cast<size_t>(node) + 1];
        std::partial_sum(
            m_first_neighbors.begin(), m_first_neighbors.end(), m_first_neighbors.begin()
        );

        std::vector<size_t> next = m_first_neighbors;
        for (size_t end = 0; end < edges.size(); ++end)
        {
            const size_t other_end = end ^ 1;
            m_neighbors[next[static_cast<size_t>(edges[end])]++] = edges[other_end];
        }
    }

    int32_t CountNodes() const
    {
        return static_cast<int32_t>(m_first_neighbors.size()) - 1;
    }

    size_t CountNeighbors(int32_t node) const
    {
        const size_t index = static_cast<size_t>(node);
        return m_first_neighbors[index + 1] - m_first_neighbors[index];
    }

    Nodes ListNeighbors(int32_t node) const
    {
        const auto first =
            m_neighbors.begin() +
            static_cast<std::ptrdiff_t>(m_first_neighbors[static_cast<size_t>(node)]);
        return Nodes(first, first + static_cast<std::ptrdiff_t>(CountNeighbors(node)));
    }

  private:
    void RequireEdge(int32_t first, int32_t second) const
    {
        const int32_t node_count = CountNodes();
        const bool is_inside =
            first >= 0 && first < node_count && second >= 0 && second < node_count;
        if (!is_inside)
            throw ArgumentError(
                "Edge ({}, {}) leaves the range of {} nodes", first, second, node_count
            );
        if (first == second)
            throw ArgumentError("Node {} has an edge to itself, so it cannot be colored", first);
    }

    std::vector<size_t> m_first_neighbors;
    Nodes m_neighbors;
};

Adjacency ReadAdjacency(const AnyArray& edges, const AnyArray& node_colors, const Stream& stream)
{
    RequireEdges(edges);
    RequireNodeColors(node_colors);
    return {node_colors.GetShape()[0], Array<int32_t, 2>(edges).List(stream)};
}

Nodes OrderByDegree(const Adjacency& adjacency)
{
    Nodes order(static_cast<size_t>(adjacency.CountNodes()));
    std::iota(order.begin(), order.end(), 0);
    std::stable_sort(order.begin(), order.end(), [&](int32_t first, int32_t second) {
        return adjacency.CountNeighbors(first) > adjacency.CountNeighbors(second);
    });
    return order;
}

Nodes OrderByVisitedNeighbors(const Adjacency& adjacency)
{
    const size_t node_count = static_cast<size_t>(adjacency.CountNodes());
    std::vector<int32_t> visited_neighbors(node_count);
    std::vector<bool> is_visited(node_count);

    std::priority_queue<std::pair<int32_t, int32_t>> candidates;
    for (int32_t node = 0; node < adjacency.CountNodes(); ++node)
        candidates.push({0, -node});

    Nodes order;
    while (!candidates.empty())
    {
        const int32_t node = -candidates.top().second;
        candidates.pop();
        if (is_visited[static_cast<size_t>(node)])
            continue;

        is_visited[static_cast<size_t>(node)] = true;
        order.push_back(node);
        for (const int32_t neighbor : adjacency.ListNeighbors(node))
        {
            const size_t index = static_cast<size_t>(neighbor);
            if (!is_visited[index])
                candidates.push({++visited_neighbors[index], -neighbor});
        }
    }
    return order;
}

Nodes OrderNodes(const Adjacency& adjacency, NodeColoringAlgorithm algorithm)
{
    switch (algorithm)
    {
    case NodeColoringAlgorithm::Mcs:
        return OrderByVisitedNeighbors(adjacency);
    case NodeColoringAlgorithm::Greedy:
        return OrderByDegree(adjacency);
    }
    throw ArgumentError("Unknown node coloring algorithm {}", static_cast<int>(algorithm));
}

Colors ColorInOrder(const Adjacency& adjacency, const Nodes& order)
{
    Colors colors(order.size(), no_color);
    for (const int32_t node : order)
    {
        const Nodes neighbors = adjacency.ListNeighbors(node);
        std::vector<bool> is_taken(neighbors.size() + 1);
        for (const int32_t neighbor : neighbors)
        {
            const int32_t color = colors[static_cast<size_t>(neighbor)];
            if (color != no_color && static_cast<size_t>(color) < is_taken.size())
                is_taken[static_cast<size_t>(color)] = true;
        }

        const auto free = std::find(is_taken.begin(), is_taken.end(), false);
        colors[static_cast<size_t>(node)] = static_cast<int32_t>(free - is_taken.begin());
    }
    return colors;
}

std::vector<Nodes> GroupNodes(const Colors& colors, int32_t color_count)
{
    if (color_count < 0)
        throw ArgumentError("Nodes cannot have {} colors", color_count);

    std::vector<Nodes> groups(static_cast<size_t>(color_count));
    for (size_t node = 0; node < colors.size(); ++node)
    {
        if (colors[node] < 0 || colors[node] >= color_count)
            throw ArgumentError(
                "Node {} has color {} but there are {} colors", node, colors[node], color_count
            );
        groups[static_cast<size_t>(colors[node])].push_back(static_cast<int32_t>(node));
    }
    return groups;
}

class ColorBalancer {
  public:
    ColorBalancer(const Adjacency& adjacency, Colors& colors, int32_t color_count)
        : m_adjacency(adjacency),
          m_colors(colors),
          m_groups(GroupNodes(colors, color_count))
    {
    }

    float MeasureRatio() const
    {
        const size_t smallest = m_groups[FindSmallest()].size();
        const size_t largest = m_groups[ListDonors().front()].size();
        if (smallest == 0)
            return std::numeric_limits<float>::infinity();
        return static_cast<float>(largest) / static_cast<float>(smallest);
    }

    bool MoveOneNode()
    {
        const size_t target = FindSmallest();
        for (const size_t donor : ListDonors())
        {
            const bool evens_out = m_groups[donor].size() > m_groups[target].size() + 1;
            if (!evens_out)
                return false;

            Nodes& nodes = m_groups[donor];
            const auto movable = std::find_if(nodes.begin(), nodes.end(), [&](int32_t node) {
                return AcceptsColor(node, static_cast<int32_t>(target));
            });
            if (movable == nodes.end())
                continue;

            m_colors[static_cast<size_t>(*movable)] = static_cast<int32_t>(target);
            m_groups[target].push_back(*movable);
            *movable = nodes.back();
            nodes.pop_back();
            return true;
        }
        return false;
    }

  private:
    size_t FindSmallest() const
    {
        const auto smallest =
            std::min_element(m_groups.begin(), m_groups.end(), [](const Nodes& a, const Nodes& b) {
                return a.size() < b.size();
            });
        return static_cast<size_t>(smallest - m_groups.begin());
    }

    std::vector<size_t> ListDonors() const
    {
        std::vector<size_t> donors(m_groups.size());
        std::iota(donors.begin(), donors.end(), size_t{0});
        std::stable_sort(donors.begin(), donors.end(), [&](size_t first, size_t second) {
            return m_groups[first].size() > m_groups[second].size();
        });
        return donors;
    }

    bool AcceptsColor(int32_t node, int32_t color) const
    {
        const Nodes neighbors = m_adjacency.ListNeighbors(node);
        return std::none_of(neighbors.begin(), neighbors.end(), [&](int32_t neighbor) {
            return m_colors[static_cast<size_t>(neighbor)] == color;
        });
    }

    const Adjacency& m_adjacency;
    Colors& m_colors;
    std::vector<Nodes> m_groups;
};

}  // namespace

int32_t ColorNodes(
    const AnyArray& edges,
    const AnyArray& node_colors,
    const Stream& stream,
    NodeColoringAlgorithm algorithm
)
{
    const Adjacency adjacency = ReadAdjacency(edges, node_colors, stream);
    if (adjacency.CountNodes() == 0)
        return 0;

    const Colors colors = ColorInOrder(adjacency, OrderNodes(adjacency, algorithm));
    node_colors.Write(0, colors.data(), colors.size(), stream);
    return *std::max_element(colors.begin(), colors.end()) + 1;
}

float BalanceNodeColors(
    const AnyArray& edges,
    const AnyArray& node_colors,
    int32_t color_count,
    float target_max_min_ratio,
    const Stream& stream,
    std::optional<int32_t> max_iterations
)
{
    const Adjacency adjacency = ReadAdjacency(edges, node_colors, stream);
    if (adjacency.CountNodes() == 0)
        return 1.0f;

    const int32_t iteration_limit = max_iterations.value_or(adjacency.CountNodes());
    if (iteration_limit < 0)
        throw ArgumentError("Balancing cannot run {} iterations", iteration_limit);

    Colors colors = Array<int32_t>(node_colors).List(stream);
    ColorBalancer balancer(adjacency, colors, color_count);
    int32_t iteration = 0;
    while (iteration < iteration_limit && balancer.MeasureRatio() > target_max_min_ratio &&
           balancer.MoveOneNode())
        ++iteration;

    const float ratio = balancer.MeasureRatio();
    if (iteration == iteration_limit && ratio > target_max_min_ratio)
        LogWarning(
            "Balancing stopped at its limit of {} iterations with a ratio of {} instead of {}",
            iteration_limit,
            ratio,
            target_max_min_ratio
        );
    node_colors.Write(0, colors.data(), colors.size(), stream);
    return ratio;
}

std::vector<AnyArray> GroupNodesByColor(
    const AnyArray& node_colors,
    int32_t color_count,
    const Stream& stream
)
{
    RequireNodeColors(node_colors);

    std::vector<AnyArray> groups;
    for (const Nodes& nodes : GroupNodes(Array<int32_t>(node_colors).List(stream), color_count))
        groups.push_back(Array<int32_t>(nodes, stream));
    return groups;
}

}  // namespace chrono_compute::utils

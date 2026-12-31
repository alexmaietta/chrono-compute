// SPDX-License-Identifier: BSD-3-Clause

#include "chrono_compute/spatial/bvh/BvhTopology.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <limits>
#include <numeric>
#include <optional>

#include "chrono_compute/spatial/bvh/kernels/BvhLimits.h"

namespace chrono_compute {

namespace {

constexpr int axis_count = 3;
constexpr int bin_count = 16;
constexpr float infinity = std::numeric_limits<float>::infinity();

using Point = std::array<float, axis_count>;

struct Box {
    Point lower = {infinity, infinity, infinity};
    Point upper = {-infinity, -infinity, -infinity};

    void Include(const Box& other)
    {
        for (int axis = 0; axis < axis_count; ++axis)
        {
            lower[axis] = std::min(lower[axis], other.lower[axis]);
            upper[axis] = std::max(upper[axis], other.upper[axis]);
        }
    }

    float GetSize(int axis) const
    {
        return upper[axis] - lower[axis];
    }

    float GetHalfArea() const
    {
        return GetSize(0) * GetSize(1) + GetSize(1) * GetSize(2) + GetSize(2) * GetSize(0);
    }

    int FindLongestAxis() const
    {
        int longest = 0;
        for (int axis = 1; axis < axis_count; ++axis)
        {
            if (GetSize(axis) > GetSize(longest))
                longest = axis;
        }
        return longest;
    }
};

struct Range {
    int32_t begin;
    int32_t end;
    int32_t node;
    int32_t depth;

    int32_t GetSize() const
    {
        return end - begin;
    }
};

struct Bin {
    Box box;
    int32_t count = 0;
};

struct BinSplit {
    int axis;
    int last_left_bin;
    float cost;
};

struct BinAxis {
    int axis;
    float origin;
    float scale;

    BinAxis(const Box& centers, int axis)
        : axis(axis),
          origin(centers.lower[axis])
    {
        const float size = centers.GetSize(axis);
        scale = size > 0.0f ? bin_count / size : 0.0f;
    }

    int FindBin(const Point& center) const
    {
        const float position = (center[axis] - origin) * scale;
        return std::clamp(static_cast<int>(position), 0, bin_count - 1);
    }
};

struct Reference {
    Box box;
    Point center;
    int32_t item;
};

using AxisBins = std::array<std::array<Bin, bin_count>, axis_count>;

int32_t CountHalvings(int32_t count)
{
    int32_t halvings = 0;
    for (int32_t remaining = count; remaining > 1; remaining = remaining / 2 + remaining % 2)
        ++halvings;
    return halvings;
}

Point ToPoint(const Vec3& value)
{
    return {value.x, value.y, value.z};
}

Point FindCenter(const Box& box)
{
    Point center = {};
    for (int axis = 0; axis < axis_count; ++axis)
        center[axis] = 0.5f * box.lower[axis] + 0.5f * box.upper[axis];

    const bool is_finite =
        std::isfinite(center[0]) && std::isfinite(center[1]) && std::isfinite(center[2]);
    return is_finite ? center : Point{};
}

std::optional<BinSplit> FindCheapestSplit(const std::array<Bin, bin_count>& bins, int axis)
{
    std::array<float, bin_count> right_costs = {};
    Box right_box;
    int32_t right_count = 0;
    for (int bin = bin_count - 1; bin > 0; --bin)
    {
        right_box.Include(bins[bin].box);
        right_count += bins[bin].count;
        right_costs[bin] = static_cast<float>(right_count) * right_box.GetHalfArea();
    }

    const int32_t total_count = right_count + bins[0].count;
    std::optional<BinSplit> best;
    Box left_box;
    int32_t left_count = 0;
    for (int bin = 0; bin < bin_count - 1; ++bin)
    {
        left_box.Include(bins[bin].box);
        left_count += bins[bin].count;
        const bool is_one_sided = left_count == 0 || left_count == total_count;
        if (is_one_sided)
            continue;

        const float cost =
            static_cast<float>(left_count) * left_box.GetHalfArea() + right_costs[bin + 1];
        if (!best || cost < best->cost)
            best = {axis, bin, cost};
    }
    return best;
}

class TopologyBuilder {
  public:
    explicit TopologyBuilder(const BvhTopologyInput& input)
        : m_input(input)
    {
        m_references.reserve(input.lowers.size());
        for (size_t item = 0; item < input.lowers.size(); ++item)
        {
            const Box box = {ToPoint(input.lowers[item]), ToPoint(input.uppers[item])};
            m_references.push_back({box, FindCenter(box), static_cast<int32_t>(item)});
        }
        SortByGroup();
    }

    BvhTopology Build()
    {
        const int32_t item_count = static_cast<int32_t>(m_references.size());
        if (item_count == 0)
            return {};

        const int32_t node_count = 2 * item_count - 1;
        BvhTopology topology;
        topology.nodes.resize(node_count);
        topology.parents.resize(node_count);

        const int32_t root = item_count > 1 ? item_count : 0;
        int32_t next_internal_node = root + 1;
        topology.parents[root] = -1;

        std::vector<Range> pending = {{0, item_count, root, 0}};
        while (!pending.empty())
        {
            const Range range = pending.back();
            pending.pop_back();

            BvhNode& node = topology.nodes[range.node];
            const bool is_one_group = !FindMiddleGroupStart(range);
            const bool is_leaf = range.GetSize() <= m_input.leaf_size && is_one_group;
            if (is_leaf)
                node = {{}, range.begin, {}, -range.GetSize()};

            const bool is_single_item = range.GetSize() == 1;
            if (is_single_item)
                continue;

            const int32_t middle = Split(range);
            const int32_t left = middle - range.begin > 1 ? next_internal_node++ : range.begin;
            const int32_t right = range.end - middle > 1 ? next_internal_node++ : middle;
            if (!is_leaf)
                node = {{}, left, {}, right};

            topology.parents[left] = range.node;
            topology.parents[right] = range.node;
            pending.push_back({range.begin, middle, left, range.depth + 1});
            pending.push_back({middle, range.end, right, range.depth + 1});
        }

        topology.primitives.reserve(m_references.size());
        for (const Reference& reference : m_references)
            topology.primitives.push_back(reference.item);
        return topology;
    }

  private:
    void SortByGroup()
    {
        const std::vector<int32_t>& groups = m_input.groups;
        if (groups.empty())
            return;

        std::stable_sort(
            m_references.begin(), m_references.end(), [&](const Reference& a, const Reference& b) {
                return groups[a.item] < groups[b.item];
            }
        );
        for (size_t position = 1; position < m_references.size(); ++position)
        {
            if (groups[m_references[position].item] != groups[m_references[position - 1].item])
                m_group_starts.push_back(static_cast<int32_t>(position));
        }
    }

    int32_t Split(const Range& range)
    {
        if (const std::optional<int32_t> group_start = FindMiddleGroupStart(range))
            return *group_start;

        const bool is_pair = range.GetSize() == 2;
        const bool is_inside_leaf = range.GetSize() <= m_input.leaf_size;
        if (is_pair || is_inside_leaf)
            return range.begin + range.GetSize() / 2;

        const Box centers = BoundCenters(range);
        const bool is_deep = range.depth + CountHalvings(range.GetSize()) >= bvh_deepest_level;
        if (is_deep || m_input.constructor == BvhConstructor::Median)
            return SplitAtMedian(range, centers);
        return SplitBySurfaceArea(range, centers);
    }

    std::optional<int32_t> FindMiddleGroupStart(const Range& range) const
    {
        const auto first =
            std::upper_bound(m_group_starts.begin(), m_group_starts.end(), range.begin);
        const auto last = std::lower_bound(first, m_group_starts.end(), range.end);
        if (first == last)
            return std::nullopt;
        return *(first + (last - first) / 2);
    }

    Box BoundCenters(const Range& range) const
    {
        Box bounds;
        for (int32_t position = range.begin; position < range.end; ++position)
        {
            const Point& center = m_references[position].center;
            bounds.Include({center, center});
        }
        return bounds;
    }

    int32_t SplitAtMedian(const Range& range, const Box& centers)
    {
        const int axis = centers.FindLongestAxis();
        const auto is_before = [axis](const Reference& a, const Reference& b) {
            const float first = a.center[axis];
            const float second = b.center[axis];
            return first < second || (first == second && a.item < b.item);
        };

        const int32_t middle = range.begin + range.GetSize() / 2;
        std::nth_element(
            m_references.begin() + range.begin,
            m_references.begin() + middle,
            m_references.begin() + range.end,
            is_before
        );
        return middle;
    }

    int32_t SplitBySurfaceArea(const Range& range, const Box& centers)
    {
        const std::array<BinAxis, axis_count> axes = {
            BinAxis(centers, 0), BinAxis(centers, 1), BinAxis(centers, 2)
        };
        const AxisBins bins = FillBins(range, axes);

        std::optional<BinSplit> best;
        for (int axis = 0; axis < axis_count; ++axis)
        {
            const std::optional<BinSplit> split = FindCheapestSplit(bins[axis], axis);
            if (split && (!best || split->cost < best->cost))
                best = split;
        }

        if (!best)
            return SplitAtMedian(range, centers);

        const BinAxis& split_axis = axes[best->axis];
        const auto is_left = [&](const Reference& reference) {
            return split_axis.FindBin(reference.center) <= best->last_left_bin;
        };
        const auto middle = std::partition(
            m_references.begin() + range.begin, m_references.begin() + range.end, is_left
        );
        return static_cast<int32_t>(middle - m_references.begin());
    }

    AxisBins FillBins(const Range& range, const std::array<BinAxis, axis_count>& axes) const
    {
        AxisBins bins = {};
        for (int32_t position = range.begin; position < range.end; ++position)
        {
            const Reference& reference = m_references[position];
            for (int axis = 0; axis < axis_count; ++axis)
            {
                Bin& bin = bins[axis][axes[axis].FindBin(reference.center)];
                bin.box.Include(reference.box);
                ++bin.count;
            }
        }
        return bins;
    }

    const BvhTopologyInput& m_input;
    std::vector<Reference> m_references;
    std::vector<int32_t> m_group_starts;
};

}  // namespace

BvhTopology BuildBvhTopology(const BvhTopologyInput& input)
{
    return TopologyBuilder(input).Build();
}

}  // namespace chrono_compute

// SPDX-License-Identifier: BSD-3-Clause

#include "chrono_compute/spatial/heightfield/Heightfield.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <utility>
#include <vector>

#include "HeightfieldRefit_kernels.h"
#include "chrono_compute/runtime/core/Error.h"
#include "chrono_compute/runtime/device/MemoryReport.h"
#include "chrono_compute/runtime/device/Stream.h"
#include "chrono_compute/runtime/device/TypedKernel.h"

namespace chrono_compute {

struct HeightfieldState {
    Array<float, 3> heights;
    Vec2 spacing;
    HeightfieldOptions options;
    std::vector<HeightfieldLevel> levels;
    Array<HeightfieldLevel> device_levels;
    Array<Vec2, 2> ranges;
    Array<HeightfieldData> data;
    std::vector<uint64_t> grid_revisions;
    uint64_t revision = 0;
};

namespace {

Vec2i CountCells(const Array<float, 3>& heights, int32_t border)
{
    const auto [grids, rows, columns] = heights.GetShape();
    return {columns - 2 * border - 1, rows - 2 * border - 1};
}

void RequireValidGrids(const Array<float, 3>& heights, int32_t border)
{
    constexpr int32_t most_cells = 1 << heightfield_deepest_level;
    const auto [grids, rows, columns] = heights.GetShape();
    if (border < 0 || border > std::min(rows, columns) / 2)
        throw ArgumentError(
            "A heightfield of {} x {} heights can't have a border of {}", rows, columns, border
        );

    const Vec2i cells = CountCells(heights, border);
    const bool has_cells = grids > 0 && std::min(cells.x, cells.y) > 0;
    if (!has_cells || std::max(cells.x, cells.y) > most_cells)
        throw ArgumentError(
            "A heightfield needs at least one grid with 1 to {} cells per side inside its border, "
            "not {} grids of {} x {}",
            most_cells,
            grids,
            cells.y,
            cells.x
        );
}

void RequireValidSpacing(const Vec2& spacing)
{
    const bool is_positive = spacing.x > 0.0f && spacing.y > 0.0f;
    if (!is_positive || !std::isfinite(spacing.x) || !std::isfinite(spacing.y))
        throw ArgumentError(
            "A heightfield needs a positive, finite spacing, not {} x {}", spacing.x, spacing.y
        );
}

std::vector<HeightfieldLevel> DescribeLevels(const Vec2i& cells)
{
    std::vector<HeightfieldLevel> levels = {{0, cells}};
    int32_t first_node = 0;
    Vec2i counts = cells;
    do
    {
        counts = {(counts.x + 1) / 2, (counts.y + 1) / 2};
        levels.push_back({first_node, counts});
        first_node += counts.x * counts.y;
    } while (std::max(counts.x, counts.y) > 1);
    return levels;
}

int32_t CountNodes(const std::vector<HeightfieldLevel>& levels)
{
    return levels.back().first_node + 1;
}

HeightfieldData DescribeData(const HeightfieldState& state)
{
    HeightfieldData heightfield = {};
    heightfield.heights = state.heights;
    heightfield.ranges = state.ranges;
    heightfield.levels = state.device_levels.GetPtr();
    heightfield.spacing = state.spacing;
    heightfield.cell_counts = state.levels.front().node_counts;
    heightfield.top_level = static_cast<int32_t>(state.levels.size()) - 1;
    heightfield.border = state.options.border;
    return heightfield;
}

std::shared_ptr<HeightfieldState> CreateState(
    const Array<float, 3>& heights,
    const Vec2& spacing,
    const HeightfieldOptions& options,
    const Stream& stream
)
{
    const ScopedMemoryLabel label("heightfield");
    RequireSameDevice(stream.GetDevice(), heights.GetDevice());
    RequireValidGrids(heights, options.border);
    RequireValidSpacing(spacing);

    const std::vector<HeightfieldLevel> levels =
        DescribeLevels(CountCells(heights, options.border));
    const int32_t grid_count = heights.GetShape()[0];
    return std::make_shared<HeightfieldState>(HeightfieldState{
        heights,
        spacing,
        options,
        levels,
        Array<HeightfieldLevel>(levels, stream),
        Empty<Vec2, 2>({grid_count, CountNodes(levels)}, heights.GetDevice()),
        Array<HeightfieldData>(std::vector<HeightfieldData>(1), stream),
        std::vector<uint64_t>(static_cast<size_t>(grid_count)),
    });
}

Vec2i CountBlocks(const HeightfieldState& state, int32_t block_level)
{
    const Vec2i& cells = state.levels.front().node_counts;
    return {((cells.x - 1) >> block_level) + 1, ((cells.y - 1) >> block_level) + 1};
}

Vec2i CountTouchedBlocks(const HeightfieldState& state, const Vec2i& posts, int32_t block_level)
{
    const auto count_along = [block_level](int32_t post_count, int32_t block_count) {
        const int32_t most_touched = ((post_count - 1) >> block_level) + 2;
        return std::min(most_touched, block_count);
    };
    const Vec2i blocks = CountBlocks(state, block_level);
    return {count_along(posts.x, blocks.x), count_along(posts.y, blocks.y)};
}

std::array<uint32_t, 3> CoverBlocks(const HeightfieldRefitPass& pass)
{
    constexpr int64_t groups_per_row = refit_groups_per_row;
    const int64_t groups =
        int64_t{pass.blocks_per_item.x} * pass.blocks_per_item.y * pass.item_count;
    const int64_t rows = (groups + groups_per_row - 1) / groups_per_row;
    return {
        static_cast<uint32_t>(std::min(groups, groups_per_row) * refit_group_length),
        static_cast<uint32_t>(rows * refit_group_length),
        1
    };
}

template <typename CountItemBlocks, typename LaunchPass>
void RefitLevels(
    const HeightfieldState& state,
    int32_t item_count,
    const CountItemBlocks& count_item_blocks,
    const LaunchPass& launch_pass
)
{
    const auto level_count = static_cast<int32_t>(state.levels.size());
    for (int32_t base = 0; base + 1 < level_count; base += refit_levels_per_pass)
    {
        const Vec2i blocks = count_item_blocks(base + refit_levels_per_pass);
        const HeightfieldRefitPass pass = {base, blocks, item_count};
        launch_pass(pass, CoverBlocks(pass));
    }
}

void RefitEveryGrid(const HeightfieldState& state, const Stream& stream)
{
    const HeightfieldData heightfield = DescribeData(state);
    RefitLevels(
        state,
        state.heights.GetShape()[0],
        [&](int32_t block_level) { return CountBlocks(state, block_level); },
        [&](const HeightfieldRefitPass& pass, const std::array<uint32_t, 3>& threads) {
            Launch(RefitEveryGridBlocks, threads, {heightfield, pass}, stream);
        }
    );
}

void RequireRegionInside(const Array<float, 3>& heights, const HeightfieldRegion& region)
{
    const auto [grids, rows, columns] = heights.GetShape();
    const auto fits = [](int32_t first, int32_t count, int32_t extent) {
        return first >= 0 && count > 0 && first < extent && count <= extent - first;
    };
    const bool is_inside = fits(region.grid, 1, grids) &&
                           fits(region.first_row, region.row_count, rows) &&
                           fits(region.first_column, region.column_count, columns);
    if (!is_inside)
        throw ArgumentError(
            "A region of {} x {} heights at row {} and column {} of grid {} isn't inside {} grids "
            "of {} x {}",
            region.row_count,
            region.column_count,
            region.first_row,
            region.first_column,
            region.grid,
            grids,
            rows,
            columns
        );
}

void MarkEveryGrid(HeightfieldState& state)
{
    ++state.revision;
    std::fill(state.grid_revisions.begin(), state.grid_revisions.end(), state.revision);
}

void MarkGrid(HeightfieldState& state, int32_t grid)
{
    ++state.revision;
    state.grid_revisions[static_cast<size_t>(grid)] = state.revision;
}

AnyArray SelectRegion(const Array<float, 3>& heights, const HeightfieldRegion& region)
{
    const ArraySlice rows = {region.first_row, region.first_row + region.row_count};
    const ArraySlice columns = {region.first_column, region.first_column + region.column_count};
    return static_cast<const AnyArray&>(heights)[{region.grid, rows, columns}];
}

}  // namespace

Heightfield::Heightfield(
    Array<float, 3> heights,
    const Vec2& spacing,
    const Stream& stream,
    const HeightfieldOptions& options
)
    : m_state(CreateState(heights, spacing, options, stream))
{
    m_state->data.Assign({DescribeData(*m_state)}, stream);
    RefitEveryGrid(*m_state, stream);
}

uint64_t Heightfield::GetId() const
{
    return m_state->data.GetPtr().address;
}

Heightfield::operator DevicePointer<HeightfieldData>() const
{
    return m_state->data.GetPtr();
}

const Device& Heightfield::GetDevice() const
{
    return m_state->heights.GetDevice();
}

const Array<float, 3>& Heightfield::GetHeights() const
{
    return m_state->heights;
}

const Vec2& Heightfield::GetSpacing() const
{
    return m_state->spacing;
}

int32_t Heightfield::GetBorder() const
{
    return m_state->options.border;
}

HeightfieldCasting Heightfield::GetHardwareCasting() const
{
    return m_state->options.hardware_casting;
}

uint64_t Heightfield::GetRevision() const
{
    return m_state->revision;
}

StructureContents Heightfield::ListContents() const
{
    return {{GetHeights()}, {GetRevision()}};
}

uint64_t Heightfield::GetGridRevision(int32_t grid) const
{
    const int32_t grid_count = m_state->heights.GetShape()[0];
    const bool is_inside = grid >= 0 && grid < grid_count;
    if (!is_inside)
        throw ArgumentError("There are {} grids and none at index {}", grid_count, grid);

    return m_state->grid_revisions[static_cast<size_t>(grid)];
}

void Heightfield::SetHeights(Array<float, 3> heights, const Stream& stream)
{
    RequireSameDevice(GetDevice(), stream.GetDevice());
    RequireSameDevice(GetDevice(), heights.GetDevice());
    if (heights.GetShape() != m_state->heights.GetShape())
    {
        const auto [grids, rows, columns] = m_state->heights.GetShape();
        throw ArgumentError(
            "New heights need the heightfield's shape of {} x {} x {}", grids, rows, columns
        );
    }

    m_state->heights = std::move(heights);
    m_state->data.Assign({DescribeData(*m_state)}, stream);
    Refit(stream);
}

void Heightfield::SetRegion(
    const HeightfieldRegion& region,
    const Array<float, 2>& heights,
    const Stream& stream
)
{
    RequireRegionInside(m_state->heights, region);
    const auto [rows, columns] = heights.GetShape();
    if (rows != region.row_count || columns != region.column_count)
        throw ArgumentError(
            "A region of {} x {} heights can't take {} x {}",
            region.row_count,
            region.column_count,
            rows,
            columns
        );

    Copy(SelectRegion(m_state->heights, region), heights, stream);
    RefitRegion(region, stream);
}

void Heightfield::Refit(const Stream& stream)
{
    RequireSameDevice(GetDevice(), stream.GetDevice());

    RefitEveryGrid(*m_state, stream);
    MarkEveryGrid(*m_state);
}

void Heightfield::Refit(const Array<int32_t>& grids, const Stream& stream)
{
    RequireSameDevice(GetDevice(), stream.GetDevice());
    RequireSameDevice(GetDevice(), grids.GetDevice());

    const HeightfieldData heightfield = DescribeData(*m_state);
    RefitLevels(
        *m_state,
        static_cast<int32_t>(grids.GetSize()),
        [&](int32_t block_level) { return CountBlocks(*m_state, block_level); },
        [&](const HeightfieldRefitPass& pass, const std::array<uint32_t, 3>& threads) {
            Launch(RefitListedGridBlocks, threads, {heightfield, pass, grids}, stream);
        }
    );
    MarkEveryGrid(*m_state);
}

void Heightfield::RefitRegion(const HeightfieldRegion& region, const Stream& stream)
{
    RequireSameDevice(GetDevice(), stream.GetDevice());
    RequireRegionInside(m_state->heights, region);

    const HeightfieldData heightfield = DescribeData(*m_state);
    const Vec2i posts = {region.column_count, region.row_count};
    RefitLevels(
        *m_state,
        1,
        [&](int32_t block_level) { return CountTouchedBlocks(*m_state, posts, block_level); },
        [&](const HeightfieldRefitPass& pass, const std::array<uint32_t, 3>& threads) {
            Launch(RefitOneRegionBlocks, threads, {heightfield, pass, region}, stream);
        }
    );
    MarkGrid(*m_state, region.grid);
}

void Heightfield::RefitRegions(
    const Array<HeightfieldRegion>& regions,
    int32_t most_rows,
    int32_t most_columns,
    const Stream& stream
)
{
    RequireSameDevice(GetDevice(), stream.GetDevice());
    RequireSameDevice(GetDevice(), regions.GetDevice());
    if (most_rows <= 0 || most_columns <= 0)
        throw ArgumentError(
            "Regions need a largest size of at least one height, not {} x {}",
            most_rows,
            most_columns
        );

    const HeightfieldData heightfield = DescribeData(*m_state);
    const Vec2i posts = {most_columns, most_rows};
    RefitLevels(
        *m_state,
        static_cast<int32_t>(regions.GetSize()),
        [&](int32_t block_level) { return CountTouchedBlocks(*m_state, posts, block_level); },
        [&](const HeightfieldRefitPass& pass, const std::array<uint32_t, 3>& threads) {
            Launch(RefitListedRegionBlocks, threads, {heightfield, pass, regions}, stream);
        }
    );
    MarkEveryGrid(*m_state);
}

}  // namespace chrono_compute

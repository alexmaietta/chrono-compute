// SPDX-License-Identifier: BSD-3-Clause

#include "chrono_compute/spatial/hash_grid/HashGrid.h"

#include <array>
#include <cstddef>
#include <limits>

#include "HashGridBuild_kernels.h"
#include "chrono_compute/runtime/core/Error.h"
#include "chrono_compute/runtime/device/MemoryReport.h"
#include "chrono_compute/runtime/device/Stream.h"
#include "chrono_compute/runtime/device/TypedKernel.h"
#include "chrono_compute/runtime/utils/LimitItems.h"
#include "chrono_compute/runtime/utils/Sort.h"

namespace chrono_compute {

namespace {

constexpr const char* memory_label = "hash grid";

int32_t CountCells(const Vec3i& dims)
{
    const bool has_positive_dims = dims.x > 0 && dims.y > 0 && dims.z > 0;
    if (!has_positive_dims)
        throw ArgumentError(
            "A hash grid needs positive dimensions, not {} x {} x {}", dims.x, dims.y, dims.z
        );

    const int64_t cell_count = int64_t{dims.x} * dims.y * dims.z;
    if (cell_count > std::numeric_limits<int32_t>::max())
        throw ArgumentError(
            "A hash grid holds at most {} cells, not {} x {} x {}",
            std::numeric_limits<int32_t>::max(),
            dims.x,
            dims.y,
            dims.z
        );
    return static_cast<int32_t>(cell_count);
}

int32_t CountCellBits(int32_t cell_count)
{
    int32_t cell_bits = 1;
    while ((int64_t{1} << cell_bits) < cell_count)
        ++cell_bits;
    return cell_bits;
}

void RequireValidInput(
    const Device& device,
    const Array<Vec3>& points,
    float radius,
    const std::optional<Array<int32_t>>& groups
)
{
    RequireSameDevice(points.GetDevice(), device);
    if (groups)
        RequireSameDevice(groups->GetDevice(), device);

    const bool is_positive = radius > 0.0f;
    if (!is_positive)
        throw ArgumentError("A hash grid needs a positive cell width, not {}", radius);
    if (groups && groups->GetSize() != points.GetSize())
        throw ArgumentError(
            "A hash grid needs one group for each of its {} points, not {}",
            points.GetSize(),
            groups->GetSize()
        );

    const bool is_contiguous = points.IsContiguous() && (!groups || groups->IsContiguous());
    if (!is_contiguous)
        throw ArgumentError("A hash grid needs contiguous points and groups");
}

}  // namespace

struct HashGrid::State {
    Vec3i dims;
    Array<uint64_t> point_keys;
    Array<int32_t> point_ids;
    Array<int32_t> cell_starts;
    Array<int32_t> cell_ends;
    Array<HashGridData> data;
    uint64_t revision;
};

HashGrid::HashGrid(const Vec3i& dims, const Stream& stream)
    : HashGrid(ScopedMemoryLabel(memory_label), dims, stream)
{
}

HashGrid::HashGrid(const ScopedMemoryLabel&, const Vec3i& dims, const Stream& stream)
{
    const Device& device = stream.GetDevice();
    const Array<int32_t> cell_starts = Empty<int32_t>({CountCells(dims)}, device);
    m_state = std::make_shared<State>(State{
        dims,
        Empty<uint64_t>({0}, device),
        Empty<int32_t>({0}, device),
        cell_starts,
        EmptyLike(cell_starts),
        Empty<HashGridData>({1}, device),
        0
    });

    HashGridData unbuilt = {};
    unbuilt.point_ids = ViewPointCount().GetPtr();
    m_state->data.Assign({unbuilt}, stream);
}

uint64_t HashGrid::GetId() const
{
    return m_state->data.GetPtr().address;
}

HashGrid::operator DevicePointer<HashGridData>() const
{
    return m_state->data.GetPtr();
}

const Device& HashGrid::GetDevice() const
{
    return m_state->data.GetDevice();
}

uint64_t HashGrid::GetRevision() const
{
    return m_state->revision;
}

StructureContents HashGrid::ListContents() const
{
    return {{}, {GetRevision()}};
}

void HashGrid::Reserve(int32_t point_count)
{
    const ScopedMemoryLabel label(memory_label);
    if (point_count <= CountReservedPoints())
        return;

    m_state->point_keys = Empty<uint64_t>({2 * point_count}, GetDevice());
    m_state->point_ids = Empty<int32_t>({2 * point_count}, GetDevice());
}

void HashGrid::Build(
    const Array<Vec3>& points,
    float radius,
    const Stream& stream,
    const std::optional<Array<int32_t>>& groups,
    const std::optional<utils::ItemCount>& point_count
)
{
    const ScopedMemoryLabel label(memory_label);
    RequireSameDevice(stream.GetDevice(), GetDevice());
    RequireValidInput(GetDevice(), points, radius, groups);

    const ItemLimit limit = utils::LimitItems(point_count, points.GetSize(), stream);
    const int32_t capacity = limit.capacity;
    if (capacity > CountReservedPoints())
        Reserve(capacity + capacity / 2);

    m_state->data.Assign({DescribeData(capacity, radius, groups.has_value())}, stream);
    ++m_state->revision;
    if (capacity == 0)
        return;

    const DevicePointer<HashGridData> grid = m_state->data.GetPtr();
    Launch(StorePointCount, {1, 1, 1}, {grid, limit}, stream);

    const LaunchSize threads = capacity;
    const DevicePointer<int32_t> group_pointer =
        groups ? groups->GetPtr() : DevicePointer<int32_t>{};
    Launch(WriteCellKeys, threads, {grid, points.GetPtr(), group_pointer}, stream);

    const int32_t group_bits = groups ? hash_grid_group_bits : 0;
    const int32_t key_bits = CountCellBits(CountCells(m_state->dims)) + group_bits;
    const bool counts_on_device = point_count && point_count->GetDeviceCount();
    const utils::ItemCount sorted_count =
        counts_on_device ? utils::ItemCount(ViewPointCount()) : utils::ItemCount(capacity);
    const ArraySlice sorted = {0, 2 * capacity};
    utils::RadixSortPairs(
        m_state->point_keys[sorted], m_state->point_ids[sorted], sorted_count, stream, 0, key_bits
    );

    m_state->cell_starts.Zero(stream);
    m_state->cell_ends.Zero(stream);
    Launch(FindCellRanges, threads, {grid}, stream);
}

int32_t HashGrid::CountReservedPoints() const
{
    return static_cast<int32_t>(m_state->point_keys.GetSize() / 2);
}

Array<int32_t> HashGrid::ViewPointCount() const
{
    const size_t offset = offsetof(HashGridData, point_count);
    return Array<int32_t>(AnyArray(m_state->data.GetBuffer(), dtype_for<int32_t>, {1}, {}, offset));
}

HashGridData HashGrid::DescribeData(int32_t point_count, float radius, bool has_groups) const
{
    HashGridData grid = {};
    grid.point_keys = m_state->point_keys.GetPtr();
    grid.point_ids = point_count > 0 ? m_state->point_ids.GetPtr() : ViewPointCount().GetPtr();
    grid.cell_starts = m_state->cell_starts.GetPtr();
    grid.cell_ends = m_state->cell_ends.GetPtr();
    grid.dims = m_state->dims;
    grid.point_count = point_count;
    grid.cell_width_inverse = 1.0f / radius;
    grid.has_groups = has_groups ? 1 : 0;
    return grid;
}

}  // namespace chrono_compute

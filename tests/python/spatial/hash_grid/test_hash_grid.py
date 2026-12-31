# SPDX-License-Identifier: BSD-3-Clause
import pytest

import chrono_compute as cc

LIST_NEIGHBORS = """
#include "chrono_compute/runtime/types/ArrayView.h"
#include "chrono_compute/spatial/hash_grid/HashGrid.slang"

[shader("compute")]
[numthreads(1, 1, 1)]
void ListNeighbors(uniform uint64_t grid,
                   uniform Vec3 center,
                   uniform float radius,
                   uniform int group,
                   uniform ArrayView<int> hits)
{
    HashGridQuery query = group < 0 ? HashGridQuery(grid, center, radius)
                                    : HashGridQuery(grid, center, radius, group);
    int point;
    while (HashGridQueryNext(query, point))
        hits[point] = hits[point] + 1;
}
"""


@pytest.fixture(scope="module")
def list_neighbors() -> cc.Kernel:
    return cc.Module(LIST_NEIGHBORS).get_kernel("ListNeighbors")


def make_row(count: int, device: cc.Device) -> cc.array:
    return cc.array([[i + 0.5, 0.5, 0.5] for i in range(count)], dtype=cc.vec3, device=device)


def list_hits(
    kernel: cc.Kernel, grid: cc.HashGrid, x: float, count: int, group: int = -1
) -> list[int]:
    hits = cc.zeros(count, dtype=cc.int32, device=grid.device)
    cc.launch(kernel, 1, inputs=[grid.id, (x, 0.5, 0.5), 0.5, group, hits])
    return [point for point, count in enumerate(hits.list()) for _ in range(count)]


def test_queries_a_hash_grid_from_a_runtime_kernel(
    list_neighbors: cc.Kernel, device: cc.Device
) -> None:
    grid = cc.HashGrid(16, 1, 1, device=device)
    grid.reserve(8)
    grid.build(make_row(8, device), radius=1.0)

    assert grid.device == device
    assert list_hits(list_neighbors, grid, 3.0, 8) == [2, 3]


def test_queries_one_group(list_neighbors: cc.Kernel, device: cc.Device) -> None:
    grid = cc.HashGrid(16, 1, 1, device=device)
    groups = cc.array([0, 1] * 4, dtype=cc.int32, device=device)
    grid.reserve(8, with_groups=True)
    grid.build(make_row(8, device), 1.0, groups=groups)

    assert list_hits(list_neighbors, grid, 3.0, 8, group=1) == [3]


def test_rejects_invalid_dims_and_cell_widths(device: cc.Device) -> None:
    with pytest.raises(cc.ArgumentError, match="positive dimensions"):
        cc.HashGrid(0, 1, 1, device=device)

    grid = cc.HashGrid(4, 4, 4, device=device)
    with pytest.raises(cc.ArgumentError, match="positive cell width"):
        grid.build(make_row(2, device), 0.0)


def test_counts_its_builds(device: cc.Device) -> None:
    grid = cc.HashGrid(16, 1, 1, device=device)
    revision = grid.revision

    grid.build(make_row(8, device), radius=1.0)

    assert grid.revision == revision + 1


def test_builds_from_a_point_count_on_the_device(device: cc.Device) -> None:
    points = cc.zeros(4, dtype=cc.vec3, device=device)
    grid = cc.HashGrid(4, 4, 4, device=device)

    grid.build(points, 1.0, point_count=cc.array([2], dtype=cc.int32, device=device))

    with pytest.raises(cc.Error):
        grid.build(points, 1.0, point_count=5)

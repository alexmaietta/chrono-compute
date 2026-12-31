# SPDX-License-Identifier: BSD-3-Clause
import pytest

import chrono_compute as cc

COUNT_OVERLAPS = """
#include "chrono_compute/runtime/types/ArrayView.h"
#include "chrono_compute/spatial/bvh/Bvh.slang"

[shader("compute")]
[numthreads(1, 1, 1)]
void CountOverlaps(uniform uint64_t bvh,
                   uniform Vec3 lower,
                   uniform Vec3 upper,
                   uniform int group,
                   uniform ArrayView<int> hits)
{
    int item;
    BvhQuery<BvhAabb> query = BvhQueryAabb(bvh, lower, upper, BvhGetGroupRoot(bvh, group));
    while (BvhQueryNext(query, item))
        hits[item] = hits[item] + 1;
}
"""


@pytest.fixture(scope="module")
def count_overlaps() -> cc.Kernel:
    return cc.Module(COUNT_OVERLAPS).get_kernel("CountOverlaps")


def make_row(count: int, device: cc.Device) -> tuple[cc.array, cc.array]:
    lowers = cc.array([[i, 0, 0] for i in range(count)], dtype=cc.vec3, device=device)
    uppers = cc.array([[i + 0.5, 1, 1] for i in range(count)], dtype=cc.vec3, device=device)
    return lowers, uppers


def list_overlaps(
    kernel: cc.Kernel, bvh: cc.Bvh, lower: float, upper: float, group: int = 0
) -> list[int]:
    hits = cc.zeros(bvh.lowers.shape, dtype=cc.int32, device=bvh.device)
    cc.launch(kernel, 1, inputs=[bvh.id, (lower, 0, 0), (upper, 1, 1), group, hits])
    return [item for item, count in enumerate(hits.list()) for _ in range(count)]


@pytest.mark.parametrize("constructor", [None, "sah", "Median", cc.BvhConstructor.LBVH])
def test_queries_a_bvh_from_a_runtime_kernel(
    constructor: cc.BvhConstructor | str | None, count_overlaps: cc.Kernel, device: cc.Device
) -> None:
    bvh = cc.Bvh(*make_row(8, device), constructor=constructor, leaf_size=2)

    assert list_overlaps(count_overlaps, bvh, 1.6, 4.2) == [2, 3, 4]


def test_queries_one_group(count_overlaps: cc.Kernel, device: cc.Device) -> None:
    groups = cc.array([0, 1] * 4, dtype=cc.int32, device=device)
    bvh = cc.Bvh(*make_row(8, device), groups=groups)

    assert bvh.groups is not None
    assert list_overlaps(count_overlaps, bvh, 1.6, 5.2, group=1) == [3, 5]


def test_refits_and_rebuilds_after_bounds_change(
    count_overlaps: cc.Kernel, device: cc.Device
) -> None:
    lowers, uppers = make_row(4, device)
    bvh = cc.Bvh(lowers, uppers)

    lowers.assign([[9 - i, 0, 0] for i in range(4)])
    uppers.assign([[9.5 - i, 1, 1] for i in range(4)])
    bvh.refit()
    assert list_overlaps(count_overlaps, bvh, 8.6, 9.2) == [0]

    bvh.rebuild("sah")
    assert list_overlaps(count_overlaps, bvh, 6.6, 8.2) == [1, 2]


def test_rebuilds_the_way_it_was_built(device: cc.Device) -> None:
    bvh = cc.Bvh(*make_row(4, device), constructor="sah")

    bvh.rebuild()
    constructors = [bvh.constructor]
    bvh.rebuild("lbvh")
    constructors.append(bvh.constructor)

    assert constructors == [cc.BvhConstructor.SAH, cc.BvhConstructor.LBVH]


def test_rejects_unknown_constructors_and_wrong_dtypes(device: cc.Device) -> None:
    lowers, uppers = make_row(2, device)

    with pytest.raises(cc.ArgumentError, match="cubql"):
        cc.Bvh(lowers, uppers, constructor="cubql")
    with pytest.raises(cc.ArgumentError):
        cc.Bvh(lowers, uppers, groups=cc.zeros(2, device=device))
    with pytest.raises(cc.ArgumentError):
        cc.Bvh(cc.zeros(6, device=device), uppers)


def test_counts_its_refits_and_rebuilds(device: cc.Device) -> None:
    bvh = cc.Bvh(*make_row(8, device))
    revision = bvh.revision

    bvh.refit()
    bvh.rebuild()

    assert bvh.revision == revision + 2


def test_measures_growth_per_group(device: cc.Device) -> None:
    lowers, uppers = make_row(8, device)
    groups = cc.array([0] * 4 + [1] * 4, dtype=cc.int32, device=device)
    bvh = cc.Bvh(lowers, uppers, groups=groups, group_count=2, track_growth=True)
    growth = cc.zeros(2, dtype=cc.float32, device=device)

    lowers.assign([[i, 0, 0] for i in [0, 1, 2, 3, 4, 60, 5, 90]])
    uppers.assign([[i + 0.5, 1, 1] for i in [0, 1, 2, 3, 4, 60, 5, 90]])
    bvh.refit()
    bvh.measure_growth(growth)

    assert bvh.track_growth
    assert bvh.group_count == 2
    assert bvh.group_roots is not None
    assert min(bvh.group_roots.list()) >= 0
    assert growth.list()[0] == 1.0
    assert growth.list()[1] > 2.0

    bvh.rebuild()
    bvh.measure_growth(growth)
    assert growth.list() == [1.0, 1.0]


def test_updates_some_groups(count_overlaps: cc.Kernel, device: cc.Device) -> None:
    lowers, uppers = make_row(4, device)
    groups = cc.array([0, 0, 1, 1], dtype=cc.int32, device=device)
    bvh = cc.Bvh(lowers, uppers, groups=groups, group_count=2)
    mask = cc.array([False, True], dtype=cc.bool, device=device)

    lowers.assign([[i, 0, 0] for i in [0, 1, 7, 8]])
    uppers.assign([[i + 0.5, 1, 1] for i in [0, 1, 7, 8]])
    bvh.refit_groups(mask)
    assert list_overlaps(count_overlaps, bvh, 1.2, 7.2, group=1) == [2]

    lowers.assign([[i, 0, 0] for i in [0, 1, 9, 5]])
    uppers.assign([[i + 0.5, 1, 1] for i in [0, 1, 9, 5]])
    bvh.rebuild_groups(mask)
    assert list_overlaps(count_overlaps, bvh, 1.2, 7.2, group=1) == [3]
    assert list_overlaps(count_overlaps, bvh, 1.2, 7.2, group=0) == [1]


def test_rejects_growth_without_tracking_or_a_group_count(device: cc.Device) -> None:
    lowers, uppers = make_row(2, device)
    groups = cc.zeros(2, dtype=cc.int32, device=device)

    assert cc.Bvh(lowers, uppers).group_roots is None
    with pytest.raises(cc.ArgumentError, match="track_growth"):
        cc.Bvh(lowers, uppers).measure_growth(cc.zeros(1, device=device))
    with pytest.raises(cc.ArgumentError, match="group_count"):
        cc.Bvh(lowers, uppers, groups=groups, track_growth=True)

# SPDX-License-Identifier: BSD-3-Clause
import chrono_compute as cc


def test_selects_and_partitions_flagged_values(device: cc.Device) -> None:
    values = cc.array([5, 6, 7, 8], dtype=cc.int32, device=device)
    flags = cc.array([0, 1, 0, 1], dtype=cc.int32, device=device)
    out = cc.zeros(4, dtype=cc.int32, device=device)

    assert cc.utils.select(values, flags, out) == 2
    assert out.list() == [6, 8, 0, 0]
    assert cc.utils.partition(values, flags, out) == 2
    assert out.list() == [6, 8, 5, 7]
    assert cc.utils.select_indices(flags, out, flag_count=3) == 1


def test_leaves_counts_on_the_device(device: cc.Device) -> None:
    values = cc.array([4, 4, 9, 9], dtype=cc.int32, device=device)
    out = cc.zeros(4, dtype=cc.int32, device=device)
    count = cc.zeros(1, dtype=cc.int32, device=device)
    value_count = cc.array([3], dtype=cc.int32, device=device)

    cc.utils.unique_consecutive(values, out, count, value_count)

    assert count.list() == [2]
    assert out.list() == [4, 9, 0, 0]


def test_selects_the_same_items_of_several_arrays(device: cc.Device) -> None:
    numbers = cc.array([5, 6, 7], dtype=cc.int32, device=device)
    points = cc.array([[0, 1, 2], [3, 4, 5], [6, 7, 8]], dtype=cc.vec3, device=device)
    flags = cc.array([1, 0, 1], dtype=cc.int32, device=device)

    kept_numbers, kept_points = cc.utils.select([numbers, points], flags)
    assert kept_numbers.list() == [5, 7]
    assert [list(point) for point in kept_points.list()] == [[0, 1, 2], [6, 7, 8]]

    targets = [cc.zeros_like(numbers), cc.zeros_like(points)]
    assert cc.utils.select([numbers, points], flags, targets) == 2
    assert targets[0].list() == [5, 7, 0]

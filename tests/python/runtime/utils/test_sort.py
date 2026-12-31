# SPDX-License-Identifier: BSD-3-Clause
from chrono_compute.utils import radix_sort_pairs, segmented_sort_pairs

import chrono_compute as cc


def test_sorts_pairs_in_the_first_half(device: cc.Device) -> None:
    keys = cc.array([2.5, -1.0, 0.5, 0, 0, 0], dtype=cc.float32, device=device)
    values = cc.array([0, 1, 2, 0, 0, 0], dtype=cc.int32, device=device)

    radix_sort_pairs(keys, values, 3)

    assert keys.list()[:3] == [-1.0, 0.5, 2.5]
    assert values.list()[:3] == [1, 2, 0]


def test_sorts_by_a_range_of_bits(device: cc.Device) -> None:
    keys = cc.array([0x21, 0x12, 0x11, 0, 0, 0], dtype=cc.uint32, device=device)
    values = cc.array([0, 1, 2, 0, 0, 0], dtype=cc.int32, device=device)

    radix_sort_pairs(keys, values, 3, begin_bit=0, end_bit=4)

    assert values.list()[:3] == [0, 2, 1]


def test_sorts_within_segment_offsets(device: cc.Device) -> None:
    keys = cc.array([3, 1, 4, 2, 0, 0, 0, 0], dtype=cc.int32, device=device)
    values = cc.array([30, 10, 40, 20, 0, 0, 0, 0], dtype=cc.int32, device=device)
    offsets = cc.array([0, 2, 4], dtype=cc.int32, device=device)

    segmented_sort_pairs(keys, values, 4, offsets)

    assert keys.list()[:4] == [1, 3, 2, 4]
    assert values.list()[:4] == [10, 30, 20, 40]


def test_leaves_items_outside_segments_in_place(device: cc.Device) -> None:
    keys = cc.array([5.0, 4.0, 3.0, 2.0, 1.0, 0, 0, 0, 0, 0], dtype=cc.float32, device=device)
    values = cc.array([0, 1, 2, 3, 4, 0, 0, 0, 0, 0], dtype=cc.int32, device=device)
    starts = cc.array([3, 0], dtype=cc.int32, device=device)
    ends = cc.array([5, 2], dtype=cc.int32, device=device)

    segmented_sort_pairs(keys, values, 5, starts, ends)

    assert values.list()[:5] == [1, 0, 2, 4, 3]


def test_sorts_segments_below_a_count_on_the_device(device: cc.Device) -> None:
    keys = cc.array([3, 1, 4, 2, 0, 0, 0, 0], dtype=cc.int32, device=device)
    values = cc.array([30, 10, 40, 20, 0, 0, 0, 0], dtype=cc.int32, device=device)
    offsets = cc.array([0, 2, 4], dtype=cc.int32, device=device)

    segmented_sort_pairs(keys, values, cc.array([3], dtype=cc.int32, device=device), offsets)

    assert keys.list()[:4] == [1, 3, 4, 2]
    assert values.list()[:4] == [10, 30, 40, 20]

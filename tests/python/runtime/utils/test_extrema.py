# SPDX-License-Identifier: BSD-3-Clause
import chrono_compute as cc


def test_finds_extremes_and_where_they_are(device: cc.Device) -> None:
    values = cc.array([3.0, -1.0, 7.0, 7.0], dtype=cc.float32, device=device)

    assert cc.utils.array_min(values) == -1.0
    assert cc.utils.array_max(values) == 7.0
    assert cc.utils.array_argmin(values) == 1
    assert cc.utils.array_argmax(values) == 2


def test_writes_extremes_of_rows_and_counted_items(device: cc.Device) -> None:
    grid = cc.array([[3, 9], [7, 2]], dtype=cc.int32, device=device)
    count = cc.array([1], dtype=cc.int32, device=device)
    out = cc.zeros(1, dtype=cc.int32, device=device)

    assert cc.utils.array_max(grid, axis=1).list() == [9, 7]
    cc.utils.array_max(grid.flatten(), out=out, value_count=count)
    assert out.list() == [3]

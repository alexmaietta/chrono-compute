# SPDX-License-Identifier: BSD-3-Clause
import chrono_compute as cc


def test_reduces_runs_of_equal_keys(device: cc.Device) -> None:
    keys = cc.array([1, 1, 3], dtype=cc.int32, device=device)
    values = cc.array([2.0, 5.0, 4.0], dtype=cc.float32, device=device)
    reduced_keys = cc.zeros(3, dtype=cc.int32, device=device)
    reduced = cc.zeros(3, dtype=cc.float32, device=device)

    assert cc.utils.reduce_by_key(keys, values, reduced_keys, reduced) == 2
    assert reduced_keys.list()[:2] == [1, 3]
    assert reduced.list()[:2] == [7.0, 4.0]

    cc.utils.reduce_by_key(
        keys, values, reduced_keys, reduced, operation=cc.utils.ReduceOperation.MIN
    )
    assert reduced.list()[:2] == [2.0, 4.0]

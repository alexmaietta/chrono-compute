# SPDX-License-Identifier: BSD-3-Clause
from chrono_compute.utils import runlength_encode

import chrono_compute as cc


def test_returns_the_run_count(device: cc.Device) -> None:
    values = cc.array([1, 1, 1, 2, 2, 3], dtype=cc.int32, device=device)
    run_values = cc.zeros(6, dtype=cc.int32, device=device)
    run_lengths = cc.zeros(6, dtype=cc.int32, device=device)

    count = runlength_encode(values, run_values, run_lengths)

    assert count == 3
    assert run_values.list()[:3] == [1, 2, 3]
    assert run_lengths.list()[:3] == [3, 2, 1]


def test_writes_the_run_count_on_the_device(device: cc.Device) -> None:
    values = cc.array([4, 4, 5, 9], dtype=cc.uint64, device=device)
    run_values = cc.zeros(4, dtype=cc.uint64, device=device)
    run_lengths = cc.zeros(4, dtype=cc.int32, device=device)
    run_count = cc.zeros(1, dtype=cc.int32, device=device)

    result = runlength_encode(values, run_values, run_lengths, run_count, value_count=3)

    assert isinstance(result, cc.array)
    assert result.list() == [2]
    assert run_lengths.list()[:2] == [2, 1]

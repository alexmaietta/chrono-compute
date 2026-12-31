# SPDX-License-Identifier: BSD-3-Clause
import numpy as np
import pytest

import chrono_compute as cc


def test_sums_a_whole_array_to_a_host_value(device: cc.Device) -> None:
    values = np.arange(5000, dtype=np.float64)

    total = cc.utils.array_sum(cc.array(values, device=device))

    assert total == values.sum()


def test_sums_along_an_axis_into_a_new_array(device: cc.Device) -> None:
    grid = np.arange(12, dtype=np.float32).reshape(3, 4)

    sums = cc.utils.array_sum(cc.array(grid, device=device), axis=1)

    assert sums.shape == (3, 1)
    assert sums.numpy().tolist() == grid.sum(axis=1, keepdims=True).tolist()


def test_takes_inner_products_into_a_given_output(device: cc.Device) -> None:
    points = cc.array(
        np.array([[1, 2, 3], [4, 5, 6]], dtype=np.float32), dtype=cc.vec3, device=device
    )
    out = cc.zeros(1, dtype=cc.float32, device=device)

    result = cc.utils.array_inner(points, points, out=out)

    assert result.ptr == out.ptr
    assert out.numpy().tolist() == [91.0]


def test_counts_items_on_the_device(device: cc.Device) -> None:
    values = cc.array([1.0, 2.0, 3.0], dtype=cc.float32, device=device)
    count = cc.array([2], dtype=cc.int32, device=device)

    assert cc.utils.array_sum(values, value_count=count) == 3.0
    assert cc.utils.array_inner(values, values, count=count) == 5.0
    assert cc.utils.array_sum(values, value_count=1) == 1.0


def test_sums_integers_and_rejects_booleans(device: cc.Device) -> None:
    assert cc.utils.array_sum(cc.array([1, 2, 3], dtype=cc.int32, device=device)) == 6
    with pytest.raises(cc.Error):
        cc.utils.array_sum(cc.zeros(4, dtype=cc.bool, device=device))


def test_records_sums_and_inner_products_on_a_tape(device: cc.Device) -> None:
    values = cc.array([1.0, 2.0, 3.0], dtype=cc.float32, device=device, requires_grad=True)
    square = cc.zeros(1, device=device, requires_grad=True)
    total = cc.zeros(1, device=device, requires_grad=True)

    with cc.Tape() as tape:
        cc.utils.array_inner(values, values, out=square)
        cc.utils.array_sum(values, out=total)
    tape.backward(grads={square: cc.ones(1, device=device), total: cc.ones(1, device=device)})

    assert values.grad is not None
    assert values.grad.list() == [3.0, 5.0, 7.0]

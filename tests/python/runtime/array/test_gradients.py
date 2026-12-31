# SPDX-License-Identifier: BSD-3-Clause
import pytest

import chrono_compute as cc


def test_creates_arrays_with_zeroed_gradients(device: cc.Device) -> None:
    arrays = [
        cc.array([1.0, 2.0], dtype=cc.float32, device=device, requires_grad=True),
        cc.empty(2, device=device, requires_grad=True),
        cc.zeros(2, device=device, requires_grad=True),
        cc.ones(2, device=device, requires_grad=True),
        cc.full(2, 3.0, device=device, requires_grad=True),
    ]

    for array in arrays:
        assert array.requires_grad
        assert array.grad is not None
        assert array.grad.list() == [0.0, 0.0]


def test_attaches_and_detaches_gradients(device: cc.Device) -> None:
    values = cc.ones(2, device=device)
    seed = cc.full(2, 5.0, device=device)
    tracked = values.with_grad(seed)

    assert not values.requires_grad
    assert values.grad is None
    assert tracked.grad is not None
    assert tracked.grad.ptr == seed.ptr
    assert tracked.ptr == values.ptr
    assert values.with_grad().requires_grad
    assert not tracked.detach().requires_grad


def test_views_keep_their_gradient(device: cc.Device) -> None:
    grid = cc.zeros((2, 3), device=device, requires_grad=True)
    row = grid[1]

    assert grid.grad is not None
    assert row.grad is not None
    assert row.grad.ptr == grid.grad[1].ptr


def test_rejects_gradients_of_integers(device: cc.Device) -> None:
    with pytest.raises(cc.ArgumentError):
        cc.zeros(2, dtype=cc.int32, device=device, requires_grad=True)

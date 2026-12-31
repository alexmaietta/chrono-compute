# SPDX-License-Identifier: BSD-3-Clause
import numpy as np
import pytest

import chrono_compute as cc


def test_casts_floats_to_integers_like_numpy(device: cc.Device) -> None:
    values = np.array([1.9, -2.7, 300.5], dtype=np.float32)
    target = cc.zeros(3, dtype=cc.int32, device=device)

    cc.utils.array_cast(cc.array(values, device=device), target)

    np.testing.assert_array_equal(target.numpy(), values.astype(np.int32))


def test_casts_vectors_component_wise(device: cc.Device) -> None:
    points = cc.array([[1.5, 2.5, 3.5]], dtype=cc.vec3, device=device)
    target = cc.zeros(1, dtype=cc.vec3h, device=device)

    cc.utils.array_cast(points, target)

    assert target.list() == [[1.5, 2.5, 3.5]]


def test_casts_floats_to_bfloat16_and_back(device: cc.Device) -> None:
    weights = cc.zeros(2, dtype=cc.bfloat16, device=device)
    floats = cc.zeros(2, dtype=cc.float32, device=device)

    cc.utils.array_cast(cc.array([1.5, 1 / 3], dtype=cc.float32, device=device), weights)
    cc.utils.array_cast(weights, floats)

    assert floats.list() == [1.5, 0.333984375]


def test_flattens_mismatched_shapes_and_casts_a_prefix(device: cc.Device) -> None:
    pairs = cc.array([[1, 2], [3, 4]], dtype=cc.vec2i, device=device)
    target = cc.zeros(4, dtype=cc.float64, device=device)

    cc.utils.array_cast(pairs, target, count=1)

    assert target.list() == [1.0, 2.0, 0.0, 0.0]


def test_rejects_arrays_of_different_shapes(device: cc.Device) -> None:
    with pytest.raises(cc.ArgumentError):
        cc.utils.array_cast(
            cc.zeros(3, dtype=cc.float32, device=device), cc.zeros(2, dtype=cc.int32, device=device)
        )

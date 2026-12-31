# SPDX-License-Identifier: BSD-3-Clause
import pytest

import chrono_compute as cc


def test_scans_inclusively_by_default(device: cc.Device) -> None:
    values = cc.array([3, 1, 4, 1], dtype=cc.int32, device=device)
    sums = cc.empty_like(values)

    cc.utils.array_scan(values, sums)
    assert sums.list() == [3, 4, 8, 9]

    cc.utils.array_scan(values, sums, inclusive=False)
    assert sums.list() == [0, 3, 4, 8]


def test_scans_each_vector_component_and_doubles(device: cc.Device) -> None:
    vectors = cc.array([[1, 2, 3], [4, 5, 6]], dtype=cc.vec3, device=device)
    vector_sums = cc.empty_like(vectors)
    doubles = cc.array([0.5, 0.25], dtype=cc.float64, device=device)
    double_sums = cc.empty_like(doubles)

    cc.utils.array_scan(vectors, vector_sums)
    cc.utils.array_scan(doubles, double_sums, inclusive=False)

    assert vector_sums.list() == [[1, 2, 3], [5, 7, 9]]
    assert double_sums.list() == [0, 0.5]


def test_rejects_outputs_of_another_dtype(device: cc.Device) -> None:
    with pytest.raises(cc.ArgumentError):
        cc.utils.array_scan(cc.zeros(4, device=device), cc.zeros(4, cc.int32, device=device))

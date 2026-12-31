# SPDX-License-Identifier: BSD-3-Clause
from chrono_compute.utils import scatter_add

import chrono_compute as cc


def test_adds_values_at_their_indices(device: cc.Device) -> None:
    values = cc.array([1.0, 2.0, 4.0], dtype=cc.float32, device=device)
    indices = cc.array([2, 0, 2], dtype=cc.int32, device=device)
    out = cc.zeros(3, device=device)

    scatter_add(values, indices, out)

    assert out.list() == [2.0, 0.0, 5.0]

# SPDX-License-Identifier: BSD-3-Clause
import numpy as np

import chrono_compute as cc


def test_reads_values_from_when_they_were_asked_for(device: cc.Device) -> None:
    values = cc.array([[1.0, 2.0], [3.0, 4.0]], dtype=cc.float32, device=device)

    readback = values.read_async()
    values.zero()

    np.testing.assert_array_equal(readback.numpy(), [[1.0, 2.0], [3.0, 4.0]])
    assert readback.shape == (2, 2)
    assert readback.dtype == cc.float32
    assert readback.is_complete


def test_reads_indexed_vectors_and_buffers(device: cc.Device) -> None:
    points = cc.array([(1, 2, 3), (4, 5, 6)], dtype=cc.vec3, device=device)
    picked = points[cc.array([1], dtype=cc.int32, device=device)]

    assert [tuple(point) for point in picked.read_async().list()] == [(4.0, 5.0, 6.0)]
    assert np.frombuffer(points.buffer.read_async(4, 8).read(), np.float32).tolist() == [2.0, 3.0]

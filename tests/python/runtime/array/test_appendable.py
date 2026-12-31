# SPDX-License-Identifier: BSD-3-Clause
from collections.abc import Iterator

import pytest

import chrono_compute as cc

KERNELS = """
#include "chrono_compute/runtime/array/AppendArrayView.h"

[shader("compute")]
[numthreads(64, 1, 1)]
void Keep<T>(uniform AppendArrayView<T> kept, uniform ArrayView<T> values, uint3 thread: SV_DispatchThreadID)
{
    int i = int(thread.x);
    if (i < Length(values) && i % 2 == 0)
        Append(kept, values[i]);
}
"""


@pytest.fixture
def deterministic_device(device: cc.Device) -> Iterator[cc.Device]:
    device.config = cc.DeviceConfig(determinism=cc.Determinism.RUN_TO_RUN)
    yield device
    device.config = cc.DeviceConfig()


def test_appends_in_thread_order(deterministic_device: cc.Device) -> None:
    device = deterministic_device
    values = cc.array([float(i) for i in range(1000)], dtype=cc.float32, device=device)
    kept = cc.zeros(600, dtype=cc.float32, device=device, appendable=True)
    keep = cc.Module(KERNELS).get_kernel("Keep")

    cc.launch(keep, 1000, inputs=[kept, values], stream=device.stream)

    assert kept.count is not None
    assert kept.count.list() == [500]
    assert kept.list()[:500] == [float(i) for i in range(0, 1000, 2)]


def test_carries_a_count_only_when_asked(device: cc.Device) -> None:
    plain = cc.zeros(4, dtype=cc.vec3, device=device)
    assert not plain.appendable
    assert plain.count is None

    for array in (plain.with_count(), cc.empty(4, dtype=cc.vec3, device=device, appendable=True)):
        assert array.appendable
        assert array.count is not None
        assert array.count.list() == [0]


def test_appends_only_to_appendable_arrays(device: cc.Device) -> None:
    values = cc.zeros(4, device=device)
    keep = cc.Module(KERNELS).get_kernel("Keep")

    with pytest.raises(cc.ArgumentError, match="appendable"):
        cc.launch(keep, 4, inputs=[values, values], stream=device.stream)

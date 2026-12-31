# SPDX-License-Identifier: BSD-3-Clause
from collections.abc import Iterator

import numpy as np
import pytest

import chrono_compute as cc

KERNELS = """
#include "chrono_compute/runtime/atomics/Atomics.slang"

[shader("compute")]
[numthreads(64, 1, 1)]
void Sum(uniform ArrayView<float> values, uniform ArrayView<float> total, uint3 thread: SV_DispatchThreadID)
{
    int i = int(thread.x);
    if (i < Length(values))
        AtomicAdd(total, 0, values[i]);
}
"""


@pytest.fixture
def deterministic_device(device: cc.Device) -> Iterator[cc.Device]:
    device.config = cc.DeviceConfig(determinism=cc.Determinism.RUN_TO_RUN)
    yield device
    device.config = cc.DeviceConfig()


def test_repeats_sums_bit_for_bit(deterministic_device: cc.Device) -> None:
    device = deterministic_device
    kernel = cc.Module(KERNELS).get_kernel("Sum")
    drawn = np.random.default_rng(5).normal(size=20000).astype(np.float32)
    values = cc.array(drawn, device=device)

    def add_up() -> list[float]:
        total = cc.zeros(1, device=device)
        cc.launch(kernel, len(drawn), inputs=[values, total], stream=device.stream)
        return total.list()

    assert add_up() == add_up()


def test_configures_the_device(deterministic_device: cc.Device) -> None:
    assert deterministic_device.config.determinism == cc.Determinism.RUN_TO_RUN
    with pytest.raises(cc.ArgumentError):
        deterministic_device.config = cc.DeviceConfig(max_records_per_thread=0)

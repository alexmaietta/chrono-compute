# SPDX-License-Identifier: BSD-3-Clause
import pytest

import chrono_compute as cc

DOUBLE = """
#include "chrono_compute/runtime/types/ArrayView.h"

[shader("compute")]
[numthreads(1, 1, 1)]
void Double(uniform ArrayView<float> values, uint3 thread: SV_DispatchThreadID)
{
    values[int(thread.x)] *= 2.0f;
}

[shader("compute")]
[numthreads(1, 1, 1)]
void Halve<T : __BuiltinFloatingPointType>(uniform ArrayView<T> values, uint3 thread: SV_DispatchThreadID)
{
    values[int(thread.x)] *= T(0.5f);
}
"""


@pytest.mark.parametrize("determinism", [cc.Determinism.NOT_GUARANTEED, cc.Determinism.RUN_TO_RUN])
def test_launches_a_preloaded_kernel_without_another_load(
    device: cc.Device, determinism: cc.Determinism, monkeypatch: pytest.MonkeyPatch
) -> None:
    kernel = cc.Module(DOUBLE).get_kernel("Double")
    values = cc.array([1.0, 2.0], dtype=cc.float32, device=device)
    monkeypatch.setattr(device, "config", cc.DeviceConfig(determinism=determinism))

    load = device.load_kernels([kernel])
    load.synchronize()
    loaded_count = device.get_kernel_progress().loaded_count
    cc.launch(kernel, 2, inputs=[values])

    assert load.is_complete
    assert load.remaining_count == 0
    assert device.get_kernel_progress().loaded_count == loaded_count
    assert values.list() == [2.0, 4.0]


def test_names_the_stage_of_each_loading_kernel(device: cc.Device) -> None:
    source = DOUBLE.replace("2.0f", "5.0f")
    load = device.load_kernels([cc.Module(source).get_kernel("Double")])

    for kernel in device.get_kernel_progress().loading:
        assert kernel.name == "Double"
        assert kernel.stage is cc.KernelStage.COMPILING
    load.synchronize()
    assert device.get_kernel_progress().loading == []


@pytest.mark.parametrize("determinism", [cc.Determinism.NOT_GUARANTEED, cc.Determinism.RUN_TO_RUN])
def test_refuses_to_preload_a_generic_kernel(
    device: cc.Device, determinism: cc.Determinism, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(device, "config", cc.DeviceConfig(determinism=determinism))

    with pytest.raises(cc.ArgumentError, match="generic"):
        device.load_kernels([cc.Module(DOUBLE).get_kernel("Halve")])


def test_launches_a_new_kernel_while_a_python_logger_listens(device: cc.Device) -> None:
    class ListLogger(cc.Logger):
        def __init__(self) -> None:
            super().__init__()
            self.messages: list[str] = []

        def debug(self, message: str) -> None:
            self.messages.append(message)

        info = warning = error = debug

    values = cc.array([1.0], dtype=cc.float32, device=device)
    logger = ListLogger()
    previous_level = cc.get_log_level()
    cc.set_logger(logger)
    cc.set_log_level(cc.LogLevel.DEBUG)
    try:
        cc.launch(
            cc.Module(DOUBLE.replace("2.0f", "3.0f")).get_kernel("Double"), 1, inputs=[values]
        )
    finally:
        cc.set_log_level(previous_level)
        cc.set_logger(None)

    assert values.list() == [3.0]
    assert logger.messages

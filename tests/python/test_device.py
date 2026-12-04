# SPDX-License-Identifier: BSD-3-Clause
from chrono_compute import device


def test_kernel_targets_are_named() -> None:
    assert [target.name for target in device.KernelTarget] == ["SPIRV", "CUDA", "METAL", "WGSL"]


def test_determinism_levels_are_ordered() -> None:
    assert [level.value for level in device.Determinism] == [0, 1, 2]
    assert device.Determinism.CROSS_BACKEND.name == "CROSS_BACKEND"

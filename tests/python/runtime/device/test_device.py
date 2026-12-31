# SPDX-License-Identifier: BSD-3-Clause
import os
import subprocess
import sys
from pathlib import Path

import pytest

import chrono_compute as cc


def test_names_the_device_and_its_stream(device: cc.Device) -> None:
    assert device.name
    assert device.total_memory > 0
    assert 0 < device.free_memory <= device.total_memory
    assert isinstance(device.supports_ray_tracing, bool)
    assert isinstance(device.supports_hardware_textures, bool)
    assert device.stream.device == device


def test_numbers_the_devices_of_each_backend_from_zero_except_the_cpu() -> None:
    *devices, cpu = cc.get_devices()

    assert cpu.alias == "cpu"

    backends = [device.alias.split(":")[0] for device in devices]
    expected = [f"{name}:{backends[:i].count(name)}" for i, name in enumerate(backends)]
    assert [device.alias for device in devices] == expected
    assert [cc.get_device(device.alias) for device in devices] == devices


def test_names_each_backend_kind_after_its_alias() -> None:
    names = {
        cc.BackendKind.VULKAN: "vulkan",
        cc.BackendKind.CUDA: "cuda",
        cc.BackendKind.HIP: "hip",
        cc.BackendKind.METAL: "metal",
        cc.BackendKind.CPU: "cpu",
    }
    for device in cc.get_devices():
        assert device.alias.split(":")[0] == names[device.backend_kind]


def test_takes_a_backend_name_for_its_first_device(device: cc.Device) -> None:
    backend = device.alias.split(":")[0]

    assert cc.Device(backend).alias == ("cpu" if backend == "cpu" else f"{backend}:0")


def test_rejects_unknown_aliases() -> None:
    with pytest.raises(cc.Error):
        cc.get_device("vulkan:99")


def test_finishes_work_on_all_of_its_streams(device: cc.Device) -> None:
    values = cc.zeros(4, dtype=cc.int32, device=device, stream=cc.Stream(device))

    device.synchronize()
    cc.synchronize()
    assert values.numpy().tolist() == [0, 0, 0, 0]


def test_rejects_a_stream_from_another_device(device: cc.Device) -> None:
    others = [d for d in cc.get_devices() if d != device]
    if not others:
        pytest.skip("needs a second device")

    with pytest.raises(cc.Error):
        cc.zeros(4, dtype=cc.int32, device=device, stream=others[0].stream)


def test_makes_its_device_current_within_its_scope(device: cc.Device) -> None:
    other = cc.get_devices()[-1]

    with cc.ScopedDevice(other) as current:
        assert current == other
        assert cc.get_device() == other
        assert cc.zeros(2, dtype=cc.int32).device == other

    assert cc.get_device() == device


def test_sets_the_current_device(device: cc.Device) -> None:
    other = cc.get_devices()[-1]

    with cc.ScopedDevice(device):
        cc.set_device(other)
        assert cc.get_device() == other

    assert cc.get_device() == device


def test_greets_once_and_times_each_device_it_creates() -> None:
    first = cc.get_devices()[0].alias
    script = "import chrono_compute as cc; devices = cc.get_devices(); cc.get_devices()"
    output = subprocess.run(
        [sys.executable, "-c", script], capture_output=True, text=True, check=True
    ).stdout

    assert output.count(f"chrono_compute {cc.get_build_info().full_version} initialized:") == 1
    assert f'     "{first}"' in output
    assert "   Cache:" in output
    assert output.count(f"Device '{first}' creation took ") == 1


@pytest.mark.skipif(sys.platform != "linux", reason="replaces the loader through LD_LIBRARY_PATH")
def test_lists_no_vulkan_devices_without_a_vulkan_loader(tmp_path: Path) -> None:
    for name in ["libvulkan.so.1", "libvulkan.so"]:
        (tmp_path / name).touch()
    script = """
import chrono_compute as cc
print([device.alias for device in cc.get_devices()])
for alias in ["vulkan:0", "unknown"]:
    try:
        cc.get_device(alias)
    except cc.ArgumentError as error:
        print(error)
"""
    output = subprocess.run(
        [sys.executable, "-c", script],
        capture_output=True,
        text=True,
        check=True,
        env={**os.environ, "LD_LIBRARY_PATH": str(tmp_path)},
    ).stdout

    *_, listed, first_error, second_error = output.splitlines()
    assert "vulkan:" not in listed
    problem = "and Vulkan is not available, The Vulkan loader was not found"
    assert first_error == f"No device is called vulkan:0, {problem}"
    assert second_error == f"No device is called unknown, {problem}"


def test_knows_which_devices_share_its_gpu(device: cc.Device) -> None:
    cpu = cc.get_device("cpu")

    assert device.is_on_same_gpu(device)
    assert device.is_on_same_gpu(cpu) == (device == cpu)
    assert device.shares_memory(cpu) <= device.is_on_same_gpu(cpu)

# SPDX-License-Identifier: BSD-3-Clause
import ctypes
import ctypes.util
import sys

import numpy as np
import pytest

import chrono_compute as cc

VK_SUCCESS = 0
VK_IMAGE_LAYOUT_GENERAL = 1
DEVICE_NAME_OFFSET = 20
DEVICE_PROPERTIES_SIZE = 1024


@pytest.fixture
def vulkan_device(device: cc.Device) -> cc.Device:
    if device.backend_kind != cc.BackendKind.VULKAN:
        pytest.skip("needs a Vulkan device")
    return device


@pytest.fixture
def vulkan(vulkan_device: cc.Device) -> ctypes.CDLL:
    name = "vulkan-1.dll" if sys.platform == "win32" else "libvulkan.so.1"
    library = ctypes.CDLL(name)
    handle = ctypes.c_void_p
    library.vkCreateInstance.argtypes = [handle, handle, ctypes.POINTER(handle)]
    library.vkEnumeratePhysicalDevices.argtypes = [handle, ctypes.POINTER(ctypes.c_uint32), handle]
    library.vkGetPhysicalDeviceProperties.argtypes = [handle, handle]
    library.vkCreateDevice.argtypes = [handle, handle, handle, ctypes.POINTER(handle)]
    return library


def make_hooks(vulkan: ctypes.CDLL, name: str, created: dict[str, int]) -> cc.vulkan.DeviceHooks:
    def create_instance(info: int) -> int:
        instance = ctypes.c_void_p()
        assert vulkan.vkCreateInstance(info, None, ctypes.byref(instance)) == VK_SUCCESS
        assert instance.value is not None
        created["instance"] = instance.value
        return instance.value

    def choose_physical_device(instance: int) -> int:
        count = ctypes.c_uint32()
        vulkan.vkEnumeratePhysicalDevices(instance, ctypes.byref(count), None)
        devices = (ctypes.c_void_p * count.value)()
        vulkan.vkEnumeratePhysicalDevices(instance, ctypes.byref(count), devices)
        for physical_device in [handle for handle in devices if handle is not None]:
            properties = ctypes.create_string_buffer(DEVICE_PROPERTIES_SIZE)
            vulkan.vkGetPhysicalDeviceProperties(physical_device, properties)
            if properties.raw[DEVICE_NAME_OFFSET:].split(b"\0")[0].decode() == name:
                created["physical_device"] = physical_device
                return physical_device
        return 0

    def create_device(physical_device: int, info: int) -> int:
        device = ctypes.c_void_p()
        result = vulkan.vkCreateDevice(physical_device, info, None, ctypes.byref(device))
        assert result == VK_SUCCESS
        assert device.value is not None
        created["device"] = device.value
        return device.value

    return cc.vulkan.DeviceHooks(create_instance, choose_physical_device, create_device)


def test_runs_work_on_a_device_its_hooks_created(
    vulkan: ctypes.CDLL, vulkan_device: cc.Device
) -> None:
    created: dict[str, int] = {}
    hooked = cc.vulkan.create_device(
        "python hooked", make_hooks(vulkan, vulkan_device.name, created)
    )

    values = cc.full(3, 7, dtype=cc.int32, device=hooked)
    handles = cc.vulkan.get_device_handles(hooked)

    np.testing.assert_array_equal(values.numpy(), [7, 7, 7])
    assert (handles.instance, handles.physical_device, handles.device) == (
        created["instance"],
        created["physical_device"],
        created["device"],
    )


def test_reports_and_locks_the_queue_of_a_stream(vulkan_device: cc.Device) -> None:
    stream = cc.Stream(vulkan_device)
    handle = cc.vulkan.get_queue_handle(stream)

    with cc.vulkan.QueueLock(stream):
        pass
    cc.zeros(4, dtype=cc.int32, device=vulkan_device, stream=stream)
    stream.synchronize()

    assert handle.queue != 0
    assert cc.vulkan.get_queue_handle(stream).queue == handle.queue


def test_copies_through_a_wrapped_texture(vulkan_device: cc.Device) -> None:
    owned = cc.Texture2D(width=2, height=1, num_channels=4, dtype=cc.uint8, device=vulkan_device)
    desc = cc.TextureDesc(
        cc.TextureDimension.TEXTURE_2D,
        2,
        cc.TextureFormat.RGBA8_UNORM,
        cc.TextureUsage.COPY_SOURCE | cc.TextureUsage.COPY_TARGET,
    )
    wrapped = cc.vulkan.wrap_texture(
        vulkan_device, cc.vulkan.get_texture_handle(owned), desc, VK_IMAGE_LAYOUT_GENERAL
    )
    texels = np.arange(8, dtype=np.uint8).reshape(1, 2, 4)
    copied = cc.zeros((1, 2, 4), dtype=cc.uint8, device=vulkan_device)

    wrapped.copy_from(texels)
    wrapped.copy_to(copied)

    np.testing.assert_array_equal(copied.numpy(), texels)
    assert cc.vulkan.get_texture_handle(wrapped) == cc.vulkan.get_texture_handle(owned)

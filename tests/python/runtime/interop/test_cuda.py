# SPDX-License-Identifier: BSD-3-Clause
import weakref

import numpy as np
import pytest

import chrono_compute as cc


class Owner:
    pass


@pytest.fixture
def native_device(cuda_device: cc.Device) -> cc.Device:
    if cuda_device.backend_kind == cc.BackendKind.VULKAN:
        pytest.skip("needs a CUDA or HIP device")
    return cuda_device


def test_finds_the_device_that_shares_a_gpu(cuda_device: cc.Device) -> None:
    ordinal = cc.cuda.find_ordinal(cuda_device)
    driver = cc.cuda.find_driver(cuda_device)

    assert ordinal is not None
    assert driver is not None
    assert cc.cuda.find_device(ordinal, driver) == cuda_device


def test_copies_into_a_mapped_buffer_in_stream_order(
    cuda_device: cc.Device, driver_device: cc.Device
) -> None:
    native = cc.Stream(driver_device)
    handle = cc.cuda.get_stream_handle(native)
    source = cc.empty(1 << 22, dtype=cc.int32, device=native.device)
    target = cc.zeros(1 << 22, dtype=cc.int32, device=cuda_device)
    mapped = cc.cuda.MappedBuffer(target.buffer)
    cuda_device.synchronize()

    for value in range(41):
        source.fill(value, stream=native)
    native.flush()
    mapped.copy_from(source.ptr, source.buffer.size, handle)
    cc.cuda.wait_for_stream(cuda_device.stream, handle)

    np.testing.assert_array_equal(target.numpy(), np.full(1 << 22, 40))
    assert mapped.ordinal == cc.cuda.find_ordinal(cuda_device)
    assert cc.cuda.find_driver(cuda_device) == driver_device.backend_kind
    assert cc.cuda.MappedBuffer(target.buffer).ptr == mapped.ptr


def test_makes_a_cuda_stream_wait_for_a_device(
    cuda_device: cc.Device, driver_device: cc.Device
) -> None:
    consumer = cc.Stream(driver_device)
    values = cc.empty(1 << 22, dtype=cc.int32)
    mapped = cc.cuda.MappedBuffer(values.buffer)
    shared = cc.cuda.wrap_buffer(consumer.device, mapped.ptr, values.buffer.size, mapped)

    for value in range(41):
        values.fill(value)
    cc.cuda.wait_for_device(cc.cuda.get_stream_handle(consumer), cuda_device)
    seen = consumer.copy_to_host(shared, 0, shared.size)

    np.testing.assert_array_equal(np.frombuffer(seen, np.int32), np.full(1 << 22, 40))


def test_wraps_a_native_stream(native_device: cc.Device) -> None:
    owner = cc.Stream(native_device)
    wrapped = cc.cuda.wrap_stream(native_device, cc.cuda.get_stream_handle(owner))

    values = cc.full(2, 5, dtype=cc.int32, stream=wrapped)
    wrapped.synchronize()

    assert cc.cuda.get_stream_handle(wrapped) == cc.cuda.get_stream_handle(owner)
    np.testing.assert_array_equal(values.numpy(), [5, 5])


def test_wrapped_memory_keeps_its_owner(native_device: cc.Device) -> None:
    memory = cc.zeros(2, dtype=cc.int32)
    owner = Owner()
    watched = weakref.ref(owner)
    wrapped = cc.cuda.wrap_buffer(native_device, memory.ptr, memory.buffer.size, owner)

    del owner
    assert watched() is not None

    del wrapped
    native_device.synchronize()
    assert watched() is None

# SPDX-License-Identifier: BSD-3-Clause
import ctypes
import gc
from typing import Any

import numpy as np
import pytest

import chrono_compute as cc


class RelabeledTensor:
    def __init__(
        self, source: cc.array, read_only: bool = False, dtype: tuple[int, int] | None = None
    ) -> None:
        self.source = source
        self.read_only = read_only
        self.dtype = dtype

    def __dlpack_device__(self) -> tuple[int, int]:
        return self.source.__dlpack_device__()

    def __dlpack__(self, **options: Any) -> Any:
        flags_offset, dtype_offset = 24, 52
        capsule = self.source.__dlpack__(**options)
        get_pointer = ctypes.pythonapi.PyCapsule_GetPointer
        get_pointer.restype = ctypes.c_void_p
        get_pointer.argtypes = [ctypes.py_object, ctypes.c_char_p]
        tensor = get_pointer(capsule, b"dltensor_versioned")

        ctypes.c_uint64.from_address(tensor + flags_offset).value = int(self.read_only)
        if self.dtype:
            (ctypes.c_uint8 * 2).from_address(tensor + dtype_offset)[:] = list(self.dtype)
        return capsule


class UnversionedTensor:
    def __init__(self, source: cc.array) -> None:
        self.source = source

    def __dlpack_device__(self) -> tuple[int, int]:
        return self.source.__dlpack_device__()

    def __dlpack__(self, *, stream: int) -> Any:
        return self.source.__dlpack__(stream=stream)


def test_exports_an_object_other_libraries_can_import(
    cuda_device: cc.Device, driver_device: cc.Device
) -> None:
    dlpack_types = {cc.BackendKind.CUDA: 2, cc.BackendKind.HIP: 10}
    exported = cc.array(np.arange(6, dtype=np.float32).reshape(2, 3), dtype=cc.vec3)

    imported = cc.from_dlpack(exported)

    assert exported.__dlpack_device__() == (
        dlpack_types[driver_device.backend_kind],
        cc.cuda.find_ordinal(cuda_device),
    )
    np.testing.assert_array_equal(imported.numpy(), exported.numpy())


def test_imports_strided_views_with_their_element_type(dlpack_device: cc.Device) -> None:
    values = np.arange(24, dtype=np.float32).reshape(4, 2, 3)

    imported = cc.from_dlpack(cc.array(values)[1:4:2], dtype=cc.vec3)

    assert imported.dtype is cc.vec3
    np.testing.assert_array_equal(imported.numpy(), values[1:4:2])


def test_imports_host_arrays(device: cc.Device) -> None:
    values = np.arange(4, dtype=np.int32)

    np.testing.assert_array_equal(cc.from_dlpack(values).numpy(), values)


def test_rejects_components_that_do_not_fit_the_element(dlpack_device: cc.Device) -> None:
    exported = cc.zeros((4, 3))

    with pytest.raises(cc.ArgumentError):
        cc.from_dlpack(exported, dtype=cc.vec4)
    with pytest.raises(cc.ArgumentError):
        cc.from_dlpack(exported, dtype=cc.int32)


def test_shares_memory_both_ways(dlpack_device: cc.Device) -> None:
    exported = cc.zeros(3, dtype=cc.int32)
    imported = cc.from_dlpack(exported)

    imported.fill(7)

    assert imported.ptr == exported.ptr
    np.testing.assert_array_equal(exported.numpy(), [7, 7, 7])


def test_keeps_shared_memory_after_the_exporter_is_gone(dlpack_device: cc.Device) -> None:
    exported = cc.full(1000, 3, dtype=cc.int32)
    imported = cc.from_dlpack(exported)

    del exported
    gc.collect()
    cc.zeros(1000, dtype=cc.int32)

    np.testing.assert_array_equal(imported.numpy(), np.full(1000, 3))


def test_orders_the_stream_that_imports_after_unfinished_work(driver_device: cc.Device) -> None:
    consumer = cc.Stream(driver_device)
    exported = cc.empty(1 << 22, dtype=cc.int32)

    for value in range(41):
        exported.fill(value)
    imported = cc.from_dlpack(exported, stream=consumer)

    assert imported.device == consumer.device
    np.testing.assert_array_equal(imported.numpy(stream=consumer), np.full(1 << 22, 40))


def test_shares_views_that_start_inside_an_array(dlpack_device: cc.Device) -> None:
    exported = cc.zeros((3, 4), dtype=cc.int32)

    cc.from_dlpack(exported[1:, 2]).fill(5)

    np.testing.assert_array_equal(exported.numpy(), [[0, 0, 0, 0], [0, 0, 5, 0], [0, 0, 5, 0]])


def test_copies_memory_the_device_does_not_own(
    cuda_device: cc.Device, driver_device: cc.Device
) -> None:
    exported = cc.empty(1 << 22, dtype=cc.int32, device=driver_device)

    for value in range(41):
        exported.fill(value)
    imported = cc.from_dlpack(exported, device=cuda_device)

    np.testing.assert_array_equal(imported.numpy(), np.full(1 << 22, 40))


def test_exports_copies_and_host_tensors_on_request(cuda_device: cc.Device) -> None:
    exported = cc.array([1.0, 2.0], dtype=cc.float32)

    copied = np.from_dlpack(exported, device="cpu", copy=True)
    exported.fill(5)

    np.testing.assert_array_equal(copied, [1, 2])
    np.testing.assert_array_equal(np.from_dlpack(exported, device="cpu"), [5, 5])
    with pytest.raises(BufferError):
        exported.__dlpack__(dl_device=(1, 0), copy=False)


def test_refuses_to_share_reversed_axes(dlpack_device: cc.Device) -> None:
    reversed_values = cc.array([1, 2, 3], dtype=cc.int32)[::-1]

    with pytest.raises(BufferError):
        reversed_values.__dlpack__()
    assert cc.from_dlpack(reversed_values.contiguous()).list() == [3, 2, 1]


def test_describes_memory_like_cuda_arrays(cuda_device: cc.Device) -> None:
    grid = cc.zeros((2, 5), dtype=cc.vec3)

    description = grid[:, 1:].__cuda_array_interface__

    assert description["shape"] == (2, 4, 3)
    assert description["strides"] == (60, 12, 4)
    assert description["typestr"] == "<f4"
    assert description["data"][0] == cc.cuda.MappedBuffer(grid.buffer).ptr + 12


def test_shares_cpu_arrays_with_numpy_both_ways() -> None:
    values = np.arange(4, dtype=np.float32)

    imported = cc.from_dlpack(values, device="cpu")
    exported = np.from_dlpack(cc.array([1.0, 2.0], dtype=cc.float32, device="cpu"))
    imported.fill(3)
    imported.device.synchronize()

    assert imported.ptr == values.ctypes.data
    assert imported.__dlpack_device__() == (1, 0)
    np.testing.assert_array_equal(values, [3, 3, 3, 3])
    np.testing.assert_array_equal(exported, [1, 2])


def test_shares_read_only_tensors_only_as_copies(cuda_device: cc.Device) -> None:
    source = cc.array([1, 2], dtype=cc.int32)
    tensor = RelabeledTensor(source, read_only=True)

    with pytest.raises(BufferError, match="copy=True"):
        cc.from_dlpack(tensor)
    copied = cc.from_dlpack(tensor, copy=True)
    copied.fill(7)

    assert copied.ptr != source.ptr
    assert source.list() == [1, 2]


def test_refuses_copies_when_told_to_share(
    cuda_device: cc.Device, driver_device: cc.Device
) -> None:
    source = cc.zeros(2)
    unmapped = cc.zeros(2, device=driver_device)

    assert cc.from_dlpack(source, copy=False).ptr == source.ptr
    if cuda_device != driver_device:
        with pytest.raises(BufferError):
            cc.from_dlpack(unmapped, device=cuda_device, copy=False)
    with pytest.raises(BufferError):
        cc.from_dlpack(np.zeros(2), copy=False)


def test_imports_from_libraries_without_dlpack_versions(cuda_device: cc.Device) -> None:
    source = cc.array([1, 2], dtype=cc.int32)

    assert cc.from_dlpack(UnversionedTensor(source)).ptr == source.ptr


def test_shares_complex_numbers_as_pairs(cuda_device: cc.Device) -> None:
    complex64 = (5, 64)
    values = np.array([[1 + 2j, 3 - 4j], [0, 5j]], dtype=np.complex64)
    source = cc.array(values.view(np.float64))
    tensor = RelabeledTensor(source, dtype=complex64)

    pairs = cc.from_dlpack(tensor)

    assert pairs.dtype is cc.vec2
    assert pairs.shape == (2, 2)
    assert pairs.ptr == source.ptr
    np.testing.assert_array_equal(pairs.numpy(), np.stack([values.real, values.imag], axis=-1))
    assert cc.from_dlpack(tensor, dtype=cc.float32).shape == (2, 2, 2)


def test_imports_complex_host_arrays(device: cc.Device) -> None:
    pairs = cc.from_dlpack(np.array([1 + 2j, 3 - 4j], dtype=np.complex128)[::-1], device=device)

    assert pairs.dtype is cc.vec2d
    assert pairs.list() == [[3.0, -4.0], [1.0, 2.0]]


def test_shares_bfloat16_both_ways(cuda_device: cc.Device) -> None:
    source = cc.array([1.5, -2.0], dtype=cc.bfloat16)

    imported = cc.from_dlpack(source)

    assert imported.dtype is cc.bfloat16
    assert imported.ptr == source.ptr
    assert imported.list() == [1.5, -2.0]

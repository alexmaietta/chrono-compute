# SPDX-License-Identifier: BSD-3-Clause
import struct

import pytest

from chrono_compute import device, tensor, util

FLOAT = 4


def create_cpu_device() -> device.Device:
    desc = device.DeviceDesc()
    desc.backend = device.Backend.CPU
    return device.Device.create(desc)


def test_dtypes_keep_their_binary_ordinals() -> None:
    assert [dtype.value for dtype in tensor.DType] == list(range(13))
    assert tensor.DType.FLOAT32.value == 11


def test_dtypes_answer_names_and_kinds() -> None:
    assert tensor.dtype_name(tensor.DType.BFLOAT16) == "bfloat16"
    assert tensor.dtype_short_name(tensor.DType.UINT16) == "u16"
    assert tensor.find_dtype("f64") == tensor.DType.FLOAT64
    assert tensor.find_dtype("float") is None
    assert tensor.dtype_bytes(tensor.DType.INT64) == 8
    assert tensor.is_float(tensor.DType.FLOAT16)
    assert tensor.is_integer(tensor.DType.UINT8)
    assert not tensor.is_signed(tensor.DType.UINT32)


def test_zeros_have_packed_strides_on_their_device() -> None:
    gpu = create_cpu_device()

    values = tensor.zeros(gpu, tensor.DType.FLOAT32, [2, 3], "values")

    assert values.shape == (2, 3)
    assert values.strides == (3, 1)
    assert (values.rank, values.elements, values.bytes) == (2, 6, 24)
    assert values.is_contiguous()
    assert values.address == values.storage.address
    assert values.get_device() is gpu
    assert values.storage.get_buffer().label == "values"
    assert tensor.zeros_like(values.slice(1, 0, 3, 2)).shape == (2, 2)


def test_views_flip_reshape_broadcast_and_reinterpret() -> None:
    batch = tensor.zeros(create_cpu_device(), tensor.DType.UINT8, (2, 6, 3, 4, 4))

    flipped = batch.slice(2, 2, -1, -1)
    by_world = batch.reshape((2, 3, 2, 3, 4, 4))
    words = batch.reinterpret(tensor.DType.UINT32)
    pose = batch.select(0, 0).select(0, 0).select(0, 0).broadcast((5, 4, 4))

    assert flipped.strides == (288, 48, -16, 4, 1)
    assert flipped.address == batch.address + 32
    assert by_world.strides == (288, 96, 48, 16, 4, 1)
    assert words.shape == (2, 6, 3, 4, 1)
    assert pose.strides == (0, 4, 1)
    assert batch.permute([4, 0, 1, 2, 3]).strides == (1, 288, 48, 16, 4)
    assert repr(batch) == "Tensor(uint8 [2, 6, 3, 4, 4] with strides [288, 48, 16, 4, 1])"


def test_views_refuse_what_they_cannot_express() -> None:
    values = tensor.zeros(create_cpu_device(), tensor.DType.FLOAT32, (4, 3))

    with pytest.raises(util.Error):
        values.slice(1, 0, 2).reshape((8,))
    with pytest.raises(util.Error):
        values.select(2, 0)
    with pytest.raises(util.Error):
        values.require_element(tensor.DType.FLOAT32, 4)
    with pytest.raises(TypeError):
        tensor.zeros(tensor.DType.FLOAT32, tuple(range(1, tensor.MAX_AXES + 2)))


def test_from_host_uploads_on_the_current_device() -> None:
    gpu = create_cpu_device()

    with device.ScopedDevice(gpu):
        values = tensor.from_host(tensor.DType.FLOAT32, struct.pack("3f", 1, 2, 3), (3,))

    assert values.get_device() is gpu
    assert device.read(values.storage) == struct.pack("3f", 1, 2, 3)
    with pytest.raises(util.Error):
        tensor.from_host(gpu, tensor.DType.FLOAT32, b"\0" * 8, (3,))


def test_borrow_views_python_memory_without_copying() -> None:
    gpu = create_cpu_device()
    memory = bytearray(struct.pack("4f", 1, 2, 3, 4))

    reversed_values = tensor.borrow(
        gpu, tensor.DType.FLOAT32, memory, tensor.Layout((4,), (-1,), 3)
    )
    device.fill(reversed_values.slice(0, 0, 1).storage, 0).wait()

    assert struct.unpack("4f", memory) == (1, 2, 3, 0)
    assert reversed_values.storage.bytes == 4 * FLOAT
    with pytest.raises(util.Error):
        tensor.borrow(gpu, tensor.DType.FLOAT32, memory, (5,))
    with pytest.raises(util.Error):
        tensor.borrow(gpu, tensor.DType.FLOAT32, memory, tensor.Layout((2, 2), (1, 1)))


def test_strided_transfers_move_elements_not_gaps() -> None:
    with device.ScopedDevice(create_cpu_device()):
        grid = tensor.from_host(tensor.DType.INT32, struct.pack("6i", *range(1, 7)), (2, 3))
        tensor.write(grid.slice(1, 2, -1, -2), struct.pack("4i", -1, -2, -3, -4)).wait()

        assert tensor.read(grid.select(1, 1)) == struct.pack("2i", 2, 5)
        assert tensor.read(grid) == struct.pack("6i", -2, 2, -1, -4, 5, -3)


def test_reads_land_in_python_memory() -> None:
    with device.ScopedDevice(create_cpu_device()):
        grid = tensor.from_host(tensor.DType.UINT16, struct.pack("4H", 1, 2, 3, 4), (2, 2))
        column = bytearray(4)

        tensor.read_async(grid.select(1, 0), column).wait()

        assert struct.unpack("2H", column) == (1, 3)


def test_copy_fill_contiguous_and_clone() -> None:
    gpu = create_cpu_device()
    queue = gpu.get_queue()
    grid = tensor.zeros(gpu, tensor.DType.FLOAT32, (2, 3))

    tensor.fill(queue, grid.slice(1, 0, 3, 2), struct.pack("f", 2)).wait()
    column = tensor.contiguous(grid.select(1, 0))
    copy = tensor.clone(grid)
    tensor.copy(grid.select(0, 0), grid.select(0, 1)).wait()

    assert column.is_contiguous()
    assert tensor.read(column) == struct.pack("2f", 2, 2)
    assert tensor.read(copy) == struct.pack("6f", 2, 0, 2, 2, 0, 2)
    assert tensor.read(grid.select(0, 0)) == struct.pack("3f", 2, 0, 2)
    with pytest.raises(util.Error):
        tensor.copy(grid, tensor.zeros(gpu, tensor.DType.FLOAT64, (2, 3)))


def test_fill_converts_python_numbers() -> None:
    with device.ScopedDevice(create_cpu_device()):
        floats = tensor.zeros(tensor.DType.FLOAT32, (2,))
        bytes_ = tensor.zeros(tensor.DType.UINT8, (3,))
        halves = tensor.zeros(tensor.DType.FLOAT16, (1,))

        tensor.fill(floats, 1.5).wait()
        tensor.fill(bytes_, 300).wait()
        tensor.fill(halves, 2**64 - 1).wait()
        assert tensor.read(halves) == struct.pack("e", float("inf"))
        tensor.fill(halves, True).wait()

        assert tensor.read(floats) == struct.pack("2f", 1.5, 1.5)
        assert tensor.read(bytes_) == bytes([44, 44, 44])
        assert tensor.read(halves) == struct.pack("e", 1.0)


def test_conversions_round_and_saturate() -> None:
    with device.ScopedDevice(create_cpu_device()):
        floats = tensor.from_host(tensor.DType.FLOAT32, struct.pack("3f", 2.9, -300, 0.5), (3,))
        integers = tensor.zeros(tensor.DType.INT8, (3,))

        tensor.convert(integers, floats).wait()
        halves = tensor.as_type(floats, tensor.DType.FLOAT16)

        assert tensor.read(integers) == struct.pack("3b", 2, -128, 0)
        assert tensor.read(halves) == struct.pack("3e", 2.900390625, -300, 0.5)
        assert tensor.convert_element(65520, tensor.DType.UINT16, tensor.DType.FLOAT16) == 0x7C00

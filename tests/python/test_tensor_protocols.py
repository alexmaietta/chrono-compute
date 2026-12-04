# SPDX-License-Identifier: BSD-3-Clause
import numpy as np
import pytest

from chrono_compute import device, tensor, util


def create_cpu_device() -> device.Device:
    desc = device.DeviceDesc()
    desc.backend = device.Backend.CPU
    return device.Device.create(desc)


def test_indexing_selects_slices_and_inserts_axes() -> None:
    with device.ScopedDevice(create_cpu_device()):
        grid = tensor.from_host(np.arange(24, dtype=np.int32).reshape(2, 3, 4))
        last_column: tensor.Index = (..., -1)

        assert np.asarray(grid[1, -1]).tolist() == [20, 21, 22, 23]
        assert np.asarray(grid[0, ::-1, 1::2]).tolist() == [[9, 11], [5, 7], [1, 3]]
        assert np.asarray(grid[last_column]).tolist() == [[3, 7, 11], [15, 19, 23]]
        assert grid[None, 0, ..., None].shape == (1, 3, 4, 1)
        assert grid[0, 2:1].shape == (0, 4)
        assert grid[0, 1:2:-1].shape == (0, 4)
        assert grid[1, 2, 3].shape == ()


def test_indexing_refuses_bad_keys() -> None:
    grid = tensor.zeros(create_cpu_device(), tensor.DType.FLOAT32, (2, 3))

    with pytest.raises(IndexError, match="out of range for axis 1"):
        grid[0, 3]
    with pytest.raises(IndexError, match="3 indices"):
        grid[0, 0, 0]
    with pytest.raises(IndexError, match="at most one"):
        grid[..., 0, ...]
    with pytest.raises(TypeError, match="not bool"):
        grid[True]
    with pytest.raises(ValueError, match="slice step"):
        grid[::0]


def test_assignment_takes_tensors_numbers_and_buffers() -> None:
    with device.ScopedDevice(create_cpu_device()):
        grid = tensor.zeros(tensor.DType.FLOAT32, (3, 2))

        grid[0] = 7
        grid[1] = np.array([1.5, 2.5], dtype=np.float64)
        grid[2] = grid[1, ::-1]
        grid[:, 0] = tensor.from_host(np.array([-1], dtype=np.int8))

        assert np.asarray(grid).tolist() == [[-1.0, 7.0], [-1.0, 2.5], [-1.0, 1.5]]
        with pytest.raises(TypeError, match="not str"):
            grid[0] = "one"  # type: ignore[assignment]


def test_assigned_buffers_are_snapshots() -> None:
    with device.ScopedDevice(create_cpu_device()):
        row = tensor.zeros(tensor.DType.INT32, (3,))
        values = np.array([1, 2, 3], dtype=np.int32)

        row[:] = values
        values[:] = 0

        assert np.asarray(row).tolist() == [1, 2, 3]


def test_arrays_share_memory_unless_a_copy_is_needed() -> None:
    with device.ScopedDevice(create_cpu_device()):
        grid = tensor.from_host(np.arange(6, dtype=np.uint16).reshape(2, 3))[:, ::-1]

        shared = np.asarray(grid)
        widened = np.asarray(grid, dtype=np.float64)
        copied = np.array(grid, copy=True)

        assert shared.ctypes.data == grid.address
        assert shared.tolist() == [[2, 1, 0], [5, 4, 3]]
        assert widened.dtype == np.float64
        assert widened.tolist() == shared.tolist()
        assert copied.ctypes.data != grid.address
        with pytest.raises(ValueError, match="copy=None"):
            np.asarray(grid, dtype=np.float32, copy=False)


def test_buffers_upload_by_their_format() -> None:
    with device.ScopedDevice(create_cpu_device()):
        strided = np.arange(8, dtype=np.int64).reshape(2, 4)[:, ::2]

        uploaded = tensor.from_host(strided)

        assert uploaded.dtype == tensor.DType.INT64
        assert uploaded.shape == (2, 2)
        assert np.asarray(uploaded).tolist() == [[0, 2], [4, 6]]
        assert tensor.from_host(b"abc").dtype == tensor.DType.UINT8
        assert tensor.from_host(np.zeros(2, dtype=np.bool_)).dtype == tensor.DType.BOOL
        with pytest.raises(util.UnsupportedError, match="has no dtype"):
            tensor.from_host(np.zeros(2, dtype=">i4"))
        with pytest.raises(util.UnsupportedError, match="has no dtype"):
            tensor.from_host(np.zeros(2, dtype=np.complex64))


def test_borrowed_buffers_alias_python_memory() -> None:
    with device.ScopedDevice(create_cpu_device()):
        values = np.zeros((2, 4), dtype=np.float32)

        column = tensor.borrow(values)[:, 1::2]
        column[:] = 2.5
        device.select_queue(column.storage).wait_idle()

        assert column.strides == (4, 2)
        assert values.tolist() == [[0, 2.5, 0, 2.5], [0, 2.5, 0, 2.5]]
        assert tensor.borrow(b"abc", tensor.Access.READ).shape == (3,)
        with pytest.raises(util.Error, match="read-only"):
            tensor.borrow(b"abc")

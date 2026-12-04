# SPDX-License-Identifier: BSD-3-Clause
from __future__ import annotations

import numpy as np
import pytest

from chrono_compute import device, tensor, util

CPU = (1, 0)


def create_cpu_device() -> device.Device:
    desc = device.DeviceDesc()
    desc.backend = device.Backend.CPU
    return device.Device.create(desc)


def test_numpy_shares_exported_views() -> None:
    with device.ScopedDevice(create_cpu_device()):
        grid = tensor.from_host(tensor.DType.INT32, np.arange(12, dtype=np.int32), (3, 4))
        view = grid.slice(0, 2, -1, -1).slice(1, 1, 4, 2)

        shared = np.from_dlpack(view)
        shared[0, 0] = -1

        assert tensor.dlpack_device(view) == CPU
        assert tensor.dl_device_type_name(CPU[0]) == "kDLCPU"
        assert shared.tolist() == [[-1, 11], [5, 7], [1, 3]]
        assert shared.ctypes.data == view.address
        assert tensor.read(grid.select(0, 2).select(0, 1)) == np.int32(-1).tobytes()


def test_numpy_arrays_import_by_borrowing() -> None:
    with device.ScopedDevice(create_cpu_device()):
        array = np.arange(6, dtype=np.float32).reshape(2, 3)[:, ::-1]

        imported = tensor.from_dlpack(array.__dlpack__(max_version=(1, 0)))
        tensor.fill(imported.select(0, 0), 9.0).wait()

        assert imported.address == array.ctypes.data
        assert imported.shape == (2, 3)
        assert imported.strides == (3, -1)
        assert array.tolist() == [[9.0, 9.0, 9.0], [5.0, 4.0, 3.0]]
        assert tensor.read(imported) == array.tobytes()


def test_read_only_arrays_need_read_access_or_a_copy() -> None:
    with device.ScopedDevice(create_cpu_device()):
        broadcast = np.broadcast_to(np.float32(2.0), (3,))

        with pytest.raises(util.Error, match="read-only"):
            tensor.from_dlpack(broadcast.__dlpack__(max_version=(1, 0)))
        read = tensor.from_dlpack(
            broadcast.__dlpack__(max_version=(1, 0)), tensor.ImportDesc(tensor.Access.READ)
        )
        copied = tensor.from_dlpack(
            broadcast.__dlpack__(max_version=(1, 0)),
            tensor.ImportDesc(copy=tensor.CopyPolicy.IF_NEEDED),
        )

        assert read.strides == (0,)
        assert read.address == broadcast.ctypes.data
        assert copied.strides == (1,)
        assert tensor.read(copied) == np.full(3, 2.0, dtype=np.float32).tobytes()


def test_capsules_are_used_once() -> None:
    with device.ScopedDevice(create_cpu_device()):
        array = np.arange(4, dtype=np.uint16)
        capsule = array.__dlpack__()

        imported = tensor.from_dlpack(capsule)

        assert imported.dtype == tensor.DType.UINT16
        assert tensor.read(imported) == array.tobytes()
        with pytest.raises(util.Error, match="used_dltensor"):
            tensor.from_dlpack(capsule)


def test_cpu_exports_refuse_streams() -> None:
    with device.ScopedDevice(create_cpu_device()):
        values = tensor.zeros(tensor.DType.FLOAT32, (2,))

        with pytest.raises(util.UnsupportedError):
            tensor.to_dlpack(values, tensor.ExportDesc(stream=5))
        unordered = tensor.to_dlpack(values, tensor.ExportDesc(tensor.UNORDERED_STREAM, CPU))

        assert tensor.from_dlpack(unordered).address == values.address


def test_producers_import_through_their_protocol() -> None:
    with device.ScopedDevice(create_cpu_device()):
        array = np.arange(3, dtype=np.uint8)

        imported = tensor.from_dlpack(array)

        assert imported.address == array.ctypes.data
        with pytest.raises(TypeError, match="__dlpack__"):
            tensor.from_dlpack(b"abc")


def test_tensor_capsules_follow_the_requested_version_and_copy() -> None:
    with device.ScopedDevice(create_cpu_device()):
        values = tensor.from_host(np.arange(4, dtype=np.float32))

        legacy = values.__dlpack__()
        versioned = values.__dlpack__(max_version=(1, 3))
        copied = tensor.from_dlpack(values.__dlpack__(max_version=(1, 3), copy=True))

        assert '"dltensor"' in repr(legacy)
        assert '"dltensor_versioned"' in repr(versioned)
        assert tensor.from_dlpack(legacy).address == values.address
        assert tensor.from_dlpack(versioned).address == values.address
        assert copied.address != values.address
        assert tensor.read(copied) == tensor.read(values)
        assert values.__dlpack_device__() == CPU
        assert tensor.dlpack_type(tensor.DType.FLOAT32) == (2, 32, 1)

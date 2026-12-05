# SPDX-License-Identifier: BSD-3-Clause
import struct

import chrono_compute_consumer
import pytest

from chrono_compute import device, tensor, util

ADD_PARAMS = struct.Struct("<QIf")


def create_cpu_device() -> device.Device:
    desc = device.DeviceDesc()
    desc.backend = device.Backend.CPU
    return device.Device.create(desc)


def test_other_modules_share_device_types() -> None:
    gpu = create_cpu_device()
    buffer = gpu.create_buffer(device.BufferDesc(4, device.MemoryType.SHARED))

    chrono_compute_consumer.buffer_view(buffer)[:] = b"seen"

    assert chrono_compute_consumer.buffer_device(buffer) is gpu
    assert bytes(buffer.host_view()) == b"seen"


def test_other_modules_share_tensors() -> None:
    grid = tensor.zeros(create_cpu_device(), tensor.DType.FLOAT32, (2, 3))

    transposed = chrono_compute_consumer.transpose(grid)

    assert isinstance(transposed, tensor.Tensor)
    assert transposed.strides == (1, 3)
    assert transposed.address == grid.address
    assert chrono_compute_consumer.dlpack_device(transposed) == (1, 0)


def test_entry_points_describe_their_kernels() -> None:
    entry = chrono_compute_consumer.copy_values

    assert entry.name == "CopyValues"
    assert entry.module.name == "arithmetic"
    assert entry.param_bytes == 24
    assert entry.group_size.x == 64
    assert entry.pointer_offsets == [8, 16]
    assert entry.passing == device.ParamsPassing.BY_VALUE
    assert entry.passed_bytes == 24


def test_entry_points_pass_large_params_by_address() -> None:
    entry = chrono_compute_consumer.add_table

    assert entry.passing == device.ParamsPassing.BY_ADDRESS
    assert entry.param_bytes == 4096
    assert entry.passed_bytes == 8


def test_other_modules_kernels_launch_from_python() -> None:
    gpu = create_cpu_device()
    queue = gpu.get_queue()
    values = gpu.create_buffer(device.BufferDesc(8))
    queue.write(values.all(), struct.pack("<2f", 1.0, 2.0))

    params = ADD_PARAMS.pack(values.address, 2, 0.5)
    queue.launch(chrono_compute_consumer.add_scalar, device.Threads(2), params)

    assert struct.unpack("<2f", queue.read_async(values.all()).bytes()) == (1.5, 2.5)


def test_runtime_launches_on_the_current_queue() -> None:
    gpu = create_cpu_device()
    with device.ScopedDevice(gpu):
        values = device.create_buffer(struct.pack("<f", 1.0))
        params = ADD_PARAMS.pack(values.address, 1, 1.0)

        operation = device.launch(chrono_compute_consumer.add_scalar, device.Threads(1), params)

        assert operation.queue is gpu.get_queue()
        assert struct.unpack("<f", device.read(values.all())) == (2.0,)


def test_graph_updates_change_kernel_params() -> None:
    gpu = create_cpu_device()
    queue = gpu.get_queue()
    values = gpu.create_buffer(device.BufferDesc(4))
    graph = queue.capture(
        lambda recorder: recorder.launch(
            chrono_compute_consumer.add_scalar,
            device.Threads(1),
            ADD_PARAMS.pack(values.address, 1, 1.0),
        )
    )

    graph.update(chrono_compute_consumer.add_scalar, ADD_PARAMS.pack(values.address, 1, 5.0))
    queue.launch(graph)

    assert struct.unpack("<f", queue.read_async(values.all()).bytes()) == (5.0,)


def test_launches_with_declared_accesses_are_unimplemented() -> None:
    gpu = create_cpu_device()
    values = gpu.create_buffer(device.BufferDesc(4))
    access = device.Access(values.all(), device.AccessMode.WRITE)
    params = ADD_PARAMS.pack(values.address, 1, 1.0)

    with pytest.raises(util.UnsupportedError, match="declared accesses isn't implemented yet"):
        gpu.get_queue().launch(
            chrono_compute_consumer.add_scalar, device.Threads(1), params, [access]
        )
    assert access.mode == device.AccessMode.WRITE
    assert device.Stages.TRANSFER | device.Stages.COMPUTE != device.Stages.NONE


def test_launches_refuse_params_of_the_wrong_size() -> None:
    queue = create_cpu_device().get_queue()

    with pytest.raises(util.Error):
        queue.launch(chrono_compute_consumer.add_scalar, device.Threads(1), b"short")

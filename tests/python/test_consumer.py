# SPDX-License-Identifier: BSD-3-Clause
import chrono_compute_consumer

from chrono_compute import device


def test_other_modules_share_device_types() -> None:
    desc = device.DeviceDesc()
    desc.backend = device.Backend.CPU
    gpu = device.Device.create(desc)
    buffer = gpu.create_buffer(device.BufferDesc(4, device.MemoryType.SHARED))

    chrono_compute_consumer.buffer_view(buffer)[:] = b"seen"

    assert chrono_compute_consumer.buffer_device(buffer) is gpu
    assert bytes(buffer.host_view()) == b"seen"

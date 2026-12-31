# SPDX-License-Identifier: BSD-3-Clause
import pytest

import chrono_compute as cc


def test_writes_fills_and_reads_bytes(device: cc.Device) -> None:
    buffer = cc.Buffer(device, 8)

    buffer.write(0, b"\xff" * 8)
    buffer.fill(1, 5, b"\x07")
    assert buffer.read(0, 8) == b"\xff\x07\x07\x07\x07\x07\xff\xff"


def test_copies_between_buffers_on_the_stream(device: cc.Device) -> None:
    source = cc.Buffer(device, 4)
    target = cc.Buffer(device, 4)

    device.stream.copy_from_host(source, 0, b"abcd")
    target.copy_from(source, 1, 0, 3)
    device.stream.synchronize()
    assert device.stream.copy_to_host(target, 0, 3) == b"bcd"


def test_raises_argument_errors_as_chrono_errors(device: cc.Device) -> None:
    buffer = cc.Buffer(device, 4)

    with pytest.raises(cc.Error):
        buffer.read(2, 4)

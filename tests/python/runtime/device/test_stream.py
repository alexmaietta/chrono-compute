# SPDX-License-Identifier: BSD-3-Clause
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pytest

import chrono_compute as cc


def test_runs_work_of_its_own(device: cc.Device) -> None:
    stream = cc.Stream(device)
    values = cc.full(3, 7, dtype=cc.int32, device=device, stream=stream)

    stream.synchronize()
    assert stream.is_complete
    assert values.numpy(stream=stream).tolist() == [7, 7, 7]


def test_sees_work_of_another_stream_after_waiting_for_its_event(device: cc.Device) -> None:
    producer = cc.Stream(device)
    consumer = cc.Stream(device)
    values = cc.full(3, 2, dtype=cc.int32, device=device, stream=producer)

    consumer.wait_event(producer.record_event())
    assert values.numpy(stream=consumer).tolist() == [2, 2, 2]


def test_sees_work_of_another_stream_after_waiting_for_the_stream(device: cc.Device) -> None:
    producer = cc.Stream(device)
    consumer = cc.Stream(device)
    values = cc.full(3, 5, dtype=cc.int32, device=device, stream=producer)

    consumer.wait_stream(producer)
    assert values.numpy(stream=consumer).tolist() == [5, 5, 5]


def test_makes_its_stream_current_within_its_scope(device: cc.Device) -> None:
    stream = cc.Stream(device)

    with cc.ScopedStream(stream) as current:
        assert current == stream
        assert device.stream == stream

    assert device.stream != stream


def test_hands_its_work_to_the_previous_stream_when_syncing_on_exit(device: cc.Device) -> None:
    values = cc.zeros(3, dtype=cc.int32, device=device)

    with cc.ScopedStream(cc.Stream(device), sync_exit=True):
        values.fill(6)

    assert values.numpy().tolist() == [6, 6, 6]


def test_sets_the_current_stream_of_its_device(device: cc.Device) -> None:
    previous = device.stream
    stream = cc.Stream(device)

    device.stream = stream
    assert device.stream == stream
    device.stream = previous


def test_reports_the_queue_kind_and_priority_it_was_given(device: cc.Device) -> None:
    copies = cc.Stream(device, queue_kind=cc.QueueKind.COPY)
    urgent = cc.Stream(device, priority=-1)
    normal = cc.Stream(device)

    assert copies.queue_kind == cc.QueueKind.COPY
    assert normal.queue_kind == cc.QueueKind.COMPUTE
    assert urgent.priority <= normal.priority == 0


def test_uploads_on_a_copy_stream_for_a_compute_stream_to_read(device: cc.Device) -> None:
    copies = cc.Stream(device, queue_kind=cc.QueueKind.COPY)
    compute = cc.Stream(device)
    values = cc.empty(4, dtype=cc.int32, device=device)

    values.assign(np.arange(4, dtype=np.int32), stream=copies)
    compute.wait_stream(copies)

    assert values.numpy(stream=compute).tolist() == [0, 1, 2, 3]


def test_rejects_kernels_on_a_copy_stream(device: cc.Device) -> None:
    copies = cc.Stream(device, queue_kind=cc.QueueKind.COPY)

    with pytest.raises(cc.UnsupportedError):
        cc.zeros(4, dtype=cc.int32, device=device, stream=copies)


def test_runs_a_stream_on_each_of_several_threads(device: cc.Device) -> None:
    def fill_and_read(value: int) -> list[int]:
        stream = cc.Stream(device)
        filled = cc.full(1024, value, dtype=cc.int32, device=device, stream=stream)
        values: list[int] = filled.numpy(stream=stream).tolist()
        return values

    with ThreadPoolExecutor(max_workers=4) as pool:
        results = list(pool.map(fill_and_read, range(4)))

    assert results == [[value] * 1024 for value in range(4)]


def test_completes_flushed_work_without_synchronizing(device: cc.Device) -> None:
    stream = cc.Stream(device)
    cc.zeros(4, dtype=cc.int32, device=device, stream=stream)

    stream.flush()
    while not stream.is_complete:
        pass

    assert stream.queue_access == cc.QueueAccess.SHARED


def test_copies_a_buffer_to_the_host_without_waiting(device: cc.Device) -> None:
    values = cc.array([1, 2, 3], dtype=cc.int32, device=device)

    readback = device.stream.copy_to_host_async(values.buffer, 4, 8)
    values.zero()

    assert np.frombuffer(readback.read(), np.int32).tolist() == [2, 3]

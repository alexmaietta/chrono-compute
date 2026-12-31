# SPDX-License-Identifier: BSD-3-Clause
import numpy as np
import pytest

import chrono_compute as cc


def test_replays_the_same_results_as_running_eagerly(device: cc.Device) -> None:
    stream = cc.Stream(device)
    counts = np.array([3, 1, 4, 1], dtype=np.int32)
    eager = cc.zeros(4, dtype=cc.int32, device=device, stream=stream)
    replayed = cc.zeros(4, dtype=cc.int32, device=device, stream=stream)
    cc.utils.array_scan(cc.array(counts, device=device, stream=stream), eager, stream=stream)

    cc.capture_begin(stream)
    assert stream.is_capturing
    cc.utils.array_scan(cc.array(counts, device=device, stream=stream), replayed, stream=stream)
    graph = cc.capture_end(stream)
    replayed.zero(stream=stream)
    cc.capture_launch(graph, stream)

    assert replayed.numpy(stream=stream).tolist() == eager.numpy(stream=stream).tolist()


def test_refuses_work_that_needs_the_host_while_capturing(device: cc.Device) -> None:
    stream = cc.Stream(device)
    values = cc.zeros(4, dtype=cc.int32, device=device, stream=stream)

    cc.capture_begin(stream)
    with pytest.raises(cc.Error):
        values.numpy(stream=stream)
    with pytest.raises(cc.Error):
        stream.synchronize()
    cc.capture_end(stream)


def test_ends_a_scoped_capture_into_a_graph(device: cc.Device) -> None:
    stream = cc.Stream(device)
    value = cc.zeros(1, dtype=cc.int32, device=device, stream=stream)

    with cc.ScopedCapture(stream=stream) as capture:
        value.fill(3, stream=stream)
    value.zero(stream=stream)
    assert capture.graph is not None
    cc.capture_launch(capture.graph, stream)

    assert value.numpy(stream=stream).tolist() == [3]


def test_abandons_a_scoped_capture_that_raises(device: cc.Device) -> None:
    stream = cc.Stream(device)

    with pytest.raises(ValueError):
        with cc.ScopedCapture(stream=stream) as capture:
            raise ValueError

    assert capture.graph is None
    assert not stream.is_capturing


def mark_picked_branch(flag: cc.array, picked: cc.array, stream: cc.Stream) -> None:
    def mark_true(picked: cc.array) -> None:
        picked.fill(1, stream=stream)

    def mark_false(picked: cc.array) -> None:
        picked.fill(2, stream=stream)

    cc.capture_if(flag, on_true=mark_true, on_false=mark_false, stream=stream, picked=picked)


def shift_while_leading(cells: cc.array, max_iterations: int, stream: cc.Stream) -> None:
    scratch = cc.empty(cells.shape[0] - 1, dtype=cc.int32, device=cells.device)

    def shift() -> None:
        cc.copy(scratch, cells[1:], stream=stream)
        cc.copy(cells[:-1], scratch, stream=stream)

    cc.capture_while(cells, shift, max_iterations, stream=stream)


def test_replays_a_captured_branch_like_an_eager_one(device: cc.Device) -> None:
    stream = cc.Stream(device)
    flag = cc.zeros(1, dtype=cc.int32, device=device, stream=stream)
    eager = cc.zeros(1, dtype=cc.int32, device=device, stream=stream)
    replayed = cc.zeros(1, dtype=cc.int32, device=device, stream=stream)

    cc.capture_begin(stream)
    mark_picked_branch(flag, replayed, stream)
    graph = cc.capture_end(stream)

    for condition in (0, 3):
        flag.fill(condition, stream=stream)
        mark_picked_branch(flag, eager, stream)
        cc.capture_launch(graph, stream)

        assert eager.numpy(stream=stream).tolist() == [1 if condition else 2]
        assert replayed.numpy(stream=stream).tolist() == eager.numpy(stream=stream).tolist()


def test_replays_a_captured_loop_like_an_eager_one(device: cc.Device) -> None:
    stream = cc.Stream(device)
    start = np.array([1, 1, 0, 4, 5], dtype=np.int32)
    eager = cc.array(start, device=device, stream=stream)
    replayed = cc.array(start, device=device, stream=stream)

    cc.capture_begin(stream)
    shift_while_leading(replayed, 6, stream)
    graph = cc.capture_end(stream)
    shift_while_leading(eager, 6, stream)
    cc.capture_launch(graph, stream)

    assert eager.numpy(stream=stream).tolist() == [0, 4, 5, 5, 5]
    assert replayed.numpy(stream=stream).tolist() == eager.numpy(stream=stream).tolist()


def test_rejects_conditions_that_are_not_int32(device: cc.Device) -> None:
    stream = cc.Stream(device)
    flag = cc.zeros(1, dtype=cc.float32, device=device, stream=stream)

    with pytest.raises(cc.Error):
        cc.capture_if(flag, stream=stream)

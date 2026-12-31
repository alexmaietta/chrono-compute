# SPDX-License-Identifier: BSD-3-Clause
import pytest

import chrono_compute as cc


def test_is_complete_before_it_is_recorded(device: cc.Device) -> None:
    assert cc.Event(device).is_complete


def test_times_the_work_between_two_events(device: cc.Device) -> None:
    stream = cc.Stream(device)
    start = stream.record_event(cc.Event(device, enable_timing=True))
    cc.zeros(1024, dtype=cc.float32, device=device, stream=stream)
    end = stream.record_event(cc.Event(device, enable_timing=True))

    end.synchronize()
    assert end.is_complete
    assert cc.get_event_elapsed_time(start, end) >= 0.0


def test_refuses_to_time_events_without_timing(device: cc.Device) -> None:
    stream = cc.Stream(device)
    start = stream.record_event()
    end = stream.record_event()

    with pytest.raises(cc.Error):
        cc.get_event_elapsed_time(start, end)

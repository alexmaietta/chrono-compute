# SPDX-License-Identifier: BSD-3-Clause
import threading

import pytest

import chrono_compute as cc


def test_frames_hold_zones_counters_and_marks(recording: cc.ProfileDomain) -> None:
    with cc.ScopedZone("outer"):
        with cc.ScopedZone("inner"):
            cc.record_counter("contacts", 12)
            cc.record_mark("reset")
    recording.begin_frame()

    [frame] = recording.frames
    assert frame.domain == recording
    assert frame.index == 0
    assert [(zone.name.text, zone.depth) for zone in frame.zones] == [("inner", 1), ("outer", 0)]
    assert [(sample.name.text, sample.value) for sample in frame.samples] == [("contacts", 12.0)]
    assert [mark.name.text for mark in frame.marks] == ["reset"]
    assert frame.start_ns <= frame.zones[1].start_ns <= frame.zones[1].end_ns <= frame.end_ns
    assert recording.current_frame == 1


def test_domains_are_shared_by_name_and_current_per_thread() -> None:
    domain = cc.ProfileDomain("python shared domain")
    seen: list[cc.ProfileDomain] = []
    thread = threading.Thread(target=lambda: seen.append(cc.ProfileDomain.current()))

    cc.ProfileDomain.set_current(domain)
    thread.start()
    thread.join()
    cc.ProfileDomain.set_current(cc.ProfileDomain.main())

    assert cc.ProfileDomain("python shared domain") == domain
    assert domain.name == "python shared domain"
    assert seen == [cc.ProfileDomain.main()]


def test_history_and_clear_drop_old_frames(recording: cc.ProfileDomain) -> None:
    cc.set_profile_history(2)
    for _ in range(4):
        recording.begin_frame()
    kept = [frame.index for frame in recording.frames]
    cc.set_profile_history(cc.default_profile_history)
    cc.clear_profile()

    assert kept == [2, 3]
    assert recording.frames == []
    assert cc.get_profile_frames() == []


def test_added_zones_land_on_named_tracks(recording: cc.ProfileDomain) -> None:
    track = cc.add_gpu_track("python queue")
    recording.add_zone(0, cc.ProfileZone("late", track=track, start_ns=1, end_ns=2))
    cc.set_thread_name("python worker")
    cc.record_mark("named")
    recording.begin_frame()

    [frame] = recording.frames
    tracks = cc.get_profile_tracks()
    assert frame.zones[0].name == cc.ProfileName("late")
    assert (tracks[track].name, tracks[track].is_gpu) == ("python queue", True)
    assert tracks[frame.marks[0].track].name == "python worker"


def test_switches_turn_recording_and_kernel_zones_on_and_off() -> None:
    cc.set_kernel_zones(True)
    has_kernel_zones = cc.has_kernel_zones()
    cc.set_kernel_zones(False)

    assert has_kernel_zones
    assert not cc.has_kernel_zones()
    assert not cc.is_profiling()
    assert cc.get_profile_time() > 0


class EventSink(cc.ProfileSink):
    def __init__(self) -> None:
        super().__init__()
        self.events: list[str] = []

    def begin_zone(self, name: cc.ProfileName) -> None:
        self.events.append(f"begin {name.text}")

    def end_zone(self, name: cc.ProfileName) -> None:
        self.events.append(f"end {name.text}")

    def record_counter(self, name: cc.ProfileName, value: float) -> None:
        self.events.append(f"counter {name.text} {value}")

    def record_mark(self, name: cc.ProfileName) -> None:
        self.events.append(f"mark {name.text}")

    def name_thread(self, name: str) -> None:
        self.events.append(f"thread {name}")


def test_python_sinks_receive_every_event() -> None:
    sink = EventSink()
    cc.add_profile_sink(sink)
    with cc.ScopedZone("zone"):
        cc.record_counter("count", 7)
        cc.record_mark("mark")
    cc.set_thread_name("main")
    cc.remove_profile_sink(sink)
    cc.record_mark("unseen")

    assert sink.events == [
        "begin zone",
        "counter count 7.0",
        "mark mark",
        "end zone",
        "thread main",
    ]


def test_a_failing_python_sink_is_removed(logged_errors: list[str]) -> None:
    class FailingSink(cc.ProfileSink):
        def record_mark(self, name: cc.ProfileName) -> None:
            raise RuntimeError("the tool is gone")

    sink = FailingSink()
    healthy = EventSink()
    cc.add_profile_sink(sink)
    cc.add_profile_sink(healthy)
    cc.record_mark("first")
    cc.record_mark("second")
    cc.remove_profile_sink(healthy)

    assert healthy.events == ["mark first", "mark second"]
    assert len(logged_errors) == 1
    assert "the tool is gone" in logged_errors.pop()


def test_nvtx_needs_a_tool(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("NVTX_INJECTION64_PATH", raising=False)

    assert not cc.attach_nvtx()


def test_roctx_needs_a_tool() -> None:
    assert not cc.attach_roctx()

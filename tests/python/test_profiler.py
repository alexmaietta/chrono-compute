# SPDX-License-Identifier: BSD-3-Clause
import json
import sys
import threading
import uuid
from collections.abc import Iterator
from contextlib import contextmanager

import pytest

from chrono_compute import profiler

MS = 1_000_000
DEFAULT_HISTORY = 300
UNUSED_INDEX = 1 << 30


def create_domain(name: str) -> profiler.Domain:
    return profiler.Domain.named(f"{name} {uuid.uuid4()}")


@contextmanager
def recording(name: str) -> Iterator[profiler.Domain]:
    domain = create_domain(name)
    profiler.set_enabled(True)
    profiler.set_thread_domain(domain)
    profiler.begin_frame(domain)
    try:
        yield domain
    finally:
        profiler.set_thread_domain(profiler.Domain.main())
        profiler.set_enabled(False)


def finish(domain: profiler.Domain) -> profiler.Frame:
    profiler.begin_frame(domain)
    return profiler.get_frames(domain)[-1]


def make_frame() -> profiler.Frame:
    outer = profiler.ZoneId.named("outer")
    inner = profiler.ZoneId.named("inner")
    frame = profiler.Frame()
    frame.end_ns = 10 * MS
    frame.zones = [
        profiler.Zone(outer, start_ns=0, end_ns=4 * MS),
        profiler.Zone(inner, depth=1, start_ns=1 * MS, end_ns=2 * MS),
    ]
    frame.samples = [profiler.Sample(profiler.ZoneId.named("depth"), time_ns=1, value=3.0)]
    frame.markers = [profiler.Marker(profiler.ZoneId.named("checkpoint"), time_ns=2)]
    return frame


def test_zone_ids_and_domains_are_named_once():
    zone = profiler.ZoneId.named("python zone")
    domain = create_domain("python domain")

    assert profiler.ZoneId.named("python zone") == zone and hash(zone) == zone.index
    assert zone.name == "python zone" and repr(zone) == "ZoneId('python zone')"
    assert profiler.ZoneId.from_index(zone.index) == zone
    assert profiler.ZoneId.from_index(UNUSED_INDEX) is None
    assert profiler.Domain.from_index(domain.index) == domain
    assert profiler.Domain.main().name == "main"
    assert profiler.get_domains()[0] == profiler.Domain.main()
    assert domain in profiler.get_domains()
    assert profiler.Domain.current() == profiler.Domain.main()


@pytest.mark.thread_unsafe(reason="recording is enabled process-wide")
def test_scoped_zones_counters_and_marks_land_in_the_frame():
    with recording("python recording") as domain:
        assert profiler.is_enabled()
        with profiler.ScopedZone("outer"), profiler.ScopedZone(profiler.ZoneId.named("inner")):
            profiler.record_counter("depth", 2)
            profiler.record_counter(profiler.ZoneId.named("depth"), 3)
            profiler.mark("checkpoint")
            profiler.mark(profiler.ZoneId.named("checkpoint"))
        frame = finish(domain)

    assert [(zone.id.name, zone.depth) for zone in frame.zones] == [("inner", 1), ("outer", 0)]
    assert [sample.value for sample in frame.samples] == [2, 3]
    assert len(frame.markers) == 2
    assert frame.domain == domain.index


def test_scoped_zone_cannot_be_entered_twice():
    scoped = profiler.ScopedZone("python reentered")

    with scoped, pytest.raises(ValueError, match="already open"):
        scoped.__enter__()
    assert scoped.zone.name == "python reentered"


@pytest.mark.thread_unsafe(reason="the frame history and clear are process-wide")
def test_frames_keep_a_limited_history_until_cleared():
    domain = create_domain("python history")
    profiler.set_history(2)
    try:
        for _ in range(5):
            profiler.begin_frame(domain)
        kept = [frame.index for frame in profiler.get_frames(domain)]
    finally:
        profiler.set_history(DEFAULT_HISTORY)

    assert kept == [2, 3]
    assert profiler.get_current_frame(domain) == 4
    assert {frame.domain for frame in profiler.get_all_frames()} >= {domain.index}
    profiler.clear()
    assert profiler.get_frames(domain) == []


def test_added_zones_shift_by_their_track_offset():
    domain = create_domain("python offset")
    track = profiler.add_gpu_track("python queue")
    profiler.set_track_offset(track, -100)
    profiler.begin_frame(domain)

    zone = profiler.Zone(profiler.ZoneId.named("kernel"), track, start_ns=1000, end_ns=3000)
    profiler.add_zone(profiler.get_current_frame(domain), zone, domain)
    [added] = finish(domain).zones

    assert (added.start_ns, added.end_ns) == (900, 2900)
    assert profiler.get_tracks()[track].name == "python queue"
    assert profiler.get_tracks()[track].gpu


class EventSink(profiler.Sink):
    def __init__(self) -> None:
        super().__init__()
        self.events: list[str] = []

    def begin(self, zone: profiler.ZoneId) -> None:
        self.events.append(f"begin {zone.name}")

    def end(self, zone: profiler.ZoneId) -> None:
        self.events.append(f"end {zone.name}")

    def counter(self, zone: profiler.ZoneId, value: float) -> None:
        self.events.append(f"counter {zone.name} {value:g}")

    def mark(self, zone: profiler.ZoneId) -> None:
        self.events.append(f"mark {zone.name}")

    def name_thread(self, name: str) -> None:
        self.events.append(f"thread {name}")


@pytest.mark.thread_unsafe(reason="sinks are process-wide")
def test_python_sinks_receive_every_event_until_removed():
    sink = EventSink()
    profiler.add_sink(sink)
    with profiler.ScopedZone("sunk"):
        profiler.record_counter("sunk counter", 7)
        profiler.mark("sunk mark")
    worker = threading.Thread(target=profiler.set_thread_name, args=("sink worker",))
    worker.start()
    worker.join()
    profiler.remove_sink(sink)
    with profiler.ScopedZone("after removal"):
        pass

    assert sink.events == [
        "begin sunk",
        "counter sunk counter 7",
        "mark sunk mark",
        "end sunk",
        "thread sink worker",
    ]


@pytest.mark.thread_unsafe(reason="sinks are process-wide")
def test_sink_errors_are_reported_as_unraisable(monkeypatch):
    class BrokenSink(profiler.Sink):
        def begin(self, zone: profiler.ZoneId) -> None:
            raise ValueError(f"broken {zone.name}")

    messages: list[str] = []
    monkeypatch.setattr(
        sys, "unraisablehook", lambda raised: messages.append(str(raised.exc_value))
    )
    sink = BrokenSink()
    profiler.add_sink(sink)
    try:
        with profiler.ScopedZone("python broken sink"):
            pass
    finally:
        profiler.remove_sink(sink)

    assert messages == ["broken python broken sink"]


def test_summarize_and_format_hand_built_frames():
    report = profiler.summarize([make_frame()])
    shallow = profiler.ReportFilter()
    shallow.depth = 1
    slowest = profiler.ReportFilter()
    slowest.order = profiler.ZoneOrder.SLOWEST
    [track] = report.tracks
    [outer] = track.zones

    assert (report.frames, report.frame_ms, report.markers) == (1, 10, 1)
    assert (outer.name, outer.ms, outer.percent) == ("outer", 4, 40)
    assert [child.name for child in outer.children] == ["inner"]
    assert report.counters[0].last == 3
    assert "inner" in profiler.format_report(report)
    assert "inner" not in profiler.format_report(report, shallow)
    assert "outer" in profiler.format_report(report, slowest)
    assert json.loads(profiler.format_report_json(report))["tracks"][0]["zones"][0]["ms"] == 4


def test_format_trace_writes_chrome_trace_events():
    trace = json.loads(profiler.format_trace([make_frame()]))
    [outer] = [event for event in trace["traceEvents"] if event["name"] == "outer"]

    assert trace["displayTimeUnit"] == "ms"
    assert (outer["ph"], outer["ts"], outer["dur"]) == ("X", 0, 4000)


def test_time_moves_forward():
    before = profiler.get_time()

    assert profiler.get_time() >= before

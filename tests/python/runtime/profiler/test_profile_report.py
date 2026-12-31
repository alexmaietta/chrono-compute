# SPDX-License-Identifier: BSD-3-Clause
import json

import chrono_compute as cc

NS_PER_MS = 1_000_000


def summarize_one_frame() -> cc.ProfileReport:
    track = cc.add_gpu_track("python report queue")
    frame = cc.ProfileFrame(
        cc.ProfileDomain.main(),
        start_ns=0,
        end_ns=10 * NS_PER_MS,
        zones=[
            cc.ProfileZone(
                "inner", track=track, depth=1, start_ns=1 * NS_PER_MS, end_ns=2 * NS_PER_MS
            ),
            cc.ProfileZone("outer", track=track, depth=0, start_ns=0, end_ns=4 * NS_PER_MS),
        ],
        samples=[cc.ProfileSample("depth", track=track, time_ns=1, value=3.0)],
        marks=[cc.ProfileMark("checkpoint", track=track)],
    )
    return cc.ProfileReport.summarize([frame])


def test_summarizes_nested_zones_and_counters() -> None:
    report = summarize_one_frame()

    assert (report.frames, report.frame_ms, report.marks) == (1, 10.0, 1)
    [track] = report.tracks
    assert (track.name, track.is_gpu, track.ms) == ("python report queue", True, 4.0)
    [outer] = track.zones
    assert (outer.name, outer.ms, outer.calls, outer.percent) == ("outer", 4.0, 1.0, 40.0)
    assert [child.name for child in outer.children] == ["inner"]
    [counter] = report.counters
    assert (counter.name, counter.samples, counter.mean, counter.last) == ("depth", 1, 3.0, 3.0)


def test_formats_filtered_text_and_json() -> None:
    report = summarize_one_frame()
    shallow = report.format_text(cc.ReportFilter(max_depth=1, order=cc.ReportOrder.SLOWEST))

    assert "    inner" in report.format_text()
    assert "outer" in shallow and "inner" not in shallow
    assert (
        json.loads(report.format_json())["tracks"][0]["zones"][0]["children"][0]["name"] == "inner"
    )


def test_chrome_trace_holds_frames_and_zones(recording: cc.ProfileDomain) -> None:
    with cc.ScopedZone("traced"):
        pass
    recording.begin_frame()

    events = json.loads(cc.format_chrome_trace(recording.frames))["traceEvents"]
    spans = [event["name"] for event in events if event["ph"] == "X"]
    assert spans == ["Frame 0", "traced"]

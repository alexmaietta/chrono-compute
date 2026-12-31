# SPDX-License-Identifier: BSD-3-Clause
import chrono_compute as cc


def gpu_zone_names(frame: cc.ProfileFrame) -> list[str]:
    tracks = cc.get_profile_tracks()
    return [zone.name.text for zone in frame.zones if tracks[zone.track].is_gpu]


def test_times_work_on_its_stream(device: cc.Device, recording: cc.ProfileDomain) -> None:
    stream = cc.Stream(device)
    with cc.ScopedGpuZone("outer", stream=stream) as zone:
        cc.set_kernel_zones(True)
        cc.zeros(64, dtype=cc.float32, device=device, stream=stream)
        cc.set_kernel_zones(False)
    stream.synchronize()
    recording.begin_frame()

    [frame] = recording.frames
    assert zone.stream == stream
    assert gpu_zone_names(frame) == ["FillComponents", "outer"]


def test_follows_the_current_stream(device: cc.Device, recording: cc.ProfileDomain) -> None:
    with cc.ScopedGpuZone("current"):
        pass
    device.synchronize()
    recording.begin_frame()

    assert gpu_zone_names(recording.frames[0]) == ["current"]

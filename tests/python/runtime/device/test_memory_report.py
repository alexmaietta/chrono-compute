# SPDX-License-Identifier: BSD-3-Clause
import pytest

import chrono_compute as cc


def test_reports_memory_by_label(device: cc.Device) -> None:
    with cc.ScopedMemoryLabel("python"):
        values = cc.zeros(1024, dtype=cc.float32, device=device)

    report = device.get_memory_report()
    use = next(use for use in report.uses if use.label == "python")

    assert use.size == 4 * values.size
    assert use.allocation_count == 1
    assert report.used_memory >= use.size
    assert report.total_memory == device.total_memory
    assert "python" in str(report)


def test_reports_pools_and_internal_memory(device: cc.Device) -> None:
    report = device.get_memory_report()

    assert report.internal_memory == sum(use.size for use in report.internal_uses)
    assert {"uploads", "reads"} <= {use.label for use in report.internal_uses}
    if report.pools is not None:
        unused = report.pools.reserved_size - report.pools.allocated_size
        assert 0 <= report.pools.largest_gap <= unused
        assert (report.pools.gap_count > 0) == (unused > 0)


def test_reports_what_the_driver_holds(device: cc.Device) -> None:
    report = device.get_memory_report()

    if report.driver_memory is None:
        assert report.driver_uses == []
    else:
        assert report.driver_memory == sum(use.size for use in report.driver_uses) > 0


def test_refuses_arrays_over_the_budget(device: cc.Device) -> None:
    device.synchronize()
    used_memory = device.get_memory_report().used_memory
    previous = device.config
    device.config = cc.DeviceConfig(memory_budget=used_memory + 1024)
    try:
        assert device.get_memory_report().memory_budget == used_memory + 1024
        with pytest.raises(cc.OutOfMemoryError, match="budget"):
            cc.zeros(1024, dtype=cc.float32, device=device)
    finally:
        device.config = previous

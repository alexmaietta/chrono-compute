# SPDX-License-Identifier: BSD-3-Clause
import chrono_compute as cc


def test_running_out_of_memory_and_losing_a_device_are_driver_errors() -> None:
    assert issubclass(cc.OutOfMemoryError, cc.DriverError)
    assert issubclass(cc.DeviceLostError, cc.DriverError)

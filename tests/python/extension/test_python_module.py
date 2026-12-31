# SPDX-License-Identifier: BSD-3-Clause
import chrono_compute_test_extension as extension
import pytest

import chrono_compute as cc


def test_shares_arrays_with_other_modules(device: cc.Device) -> None:
    assert extension.measure_array(cc.zeros(4, dtype=cc.float32, device=device)) == 4


def test_raises_chrono_compute_errors_from_other_modules() -> None:
    with pytest.raises(cc.ArgumentError, match="Rejected in another module"):
        extension.reject()

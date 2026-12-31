# SPDX-License-Identifier: BSD-3-Clause
import pytest

import chrono_compute as cc


@pytest.mark.parametrize("value", [0.1, -1.0 / 3.0, 12345678.912345678])
def test_splits_doubles_into_float_pairs(value: float) -> None:
    pair = cc.DoubleFloat.from_double(value)

    assert pair.to_double() == pytest.approx(value, rel=2.0**-46)

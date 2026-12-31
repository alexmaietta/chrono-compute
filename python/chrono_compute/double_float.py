# SPDX-License-Identifier: BSD-3-Clause
from typing import Self

import numpy as np

from ._structs import struct
from .types import float32


@struct
class DoubleFloat:
    high: float32
    low: float32

    @classmethod
    def from_double(cls, value: float) -> Self:
        with np.errstate(over="ignore"):
            high = float(np.float32(value))
        low = float(np.float32(value - high)) if np.isfinite(high) else 0.0
        return cls(high=high, low=low)

    def to_double(self) -> float:
        return float(self.high) + float(self.low)

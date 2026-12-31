# SPDX-License-Identifier: BSD-3-Clause
from ._structs import struct
from .types import int32


@struct
class HeightfieldRegion:
    grid: int32
    first_row: int32
    first_column: int32
    row_count: int32
    column_count: int32

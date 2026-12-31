# SPDX-License-Identifier: BSD-3-Clause
import numpy as np
import pytest

import chrono_compute as cc

DOUBLE_SELECTED = """
#include "chrono_compute/runtime/types/ArrayView.h"

[shader("compute")]
[numthreads(64, 1, 1)]
void DoubleSelected(uniform IndexedArrayView<float> values, uint3 thread: SV_DispatchThreadID)
{
    int i = int(thread.x);
    if (i >= values.shape[0])
        return;

    values[i] = 2.0 * values[i];
}
"""


def count_up_grid(device: cc.Device) -> cc.array:
    return cc.array(np.arange(12, dtype=np.int32).reshape(3, 4), device=device)


def test_indexes_arrays_with_index_arrays(device: cc.Device) -> None:
    grid = count_up_grid(device)
    rows = cc.array([2, 0], dtype=cc.int32, device=device)
    columns = cc.array([3, 1], dtype=cc.int32, device=device)

    picked_rows = grid[rows]
    picked_columns = grid[:, columns]
    corners = cc.indexedarray(grid, [rows, columns])

    assert isinstance(picked_rows, cc.indexedarray)
    assert picked_rows.indices[1] is None
    assert picked_rows.lookups[1].list() == [0, 1, 2, 3]
    assert picked_rows.shape == (2, 4)
    assert picked_rows.list() == [8, 9, 10, 11, 0, 1, 2, 3]
    np.testing.assert_array_equal(picked_columns.numpy(), [[3, 1], [7, 5], [11, 9]])
    assert corners.contiguous().list() == [11, 9, 3, 1]


def test_writes_through_its_indices(device: cc.Device) -> None:
    grid = count_up_grid(device)
    first_row = grid[cc.array([0], dtype=cc.int32, device=device)]
    last_column = grid[:, cc.array([3], dtype=cc.int32, device=device)]
    middle_row = grid[cc.array([1], dtype=cc.int32, device=device)]

    first_row.assign([[9, 9, 9, 9]])
    last_column.fill(-1)
    middle_row.zero()

    np.testing.assert_array_equal(grid.numpy(), [[9, 9, 9, -1], [0, 0, 0, 0], [8, 9, 10, -1]])


def test_launches_kernels_on_indexed_arrays(device: cc.Device) -> None:
    values = cc.array([1.0, 2.0, 3.0, 4.0], dtype=cc.float32, device=device)
    selected = values[cc.array([3, 0], dtype=cc.int32, device=device)]

    cc.launch(cc.Module(DOUBLE_SELECTED).get_kernel("DoubleSelected"), 2, inputs=[selected])

    assert values.list() == [2.0, 2.0, 3.0, 8.0]


def test_rejects_index_arrays_that_are_not_one_dimensional_int32(device: cc.Device) -> None:
    grid = count_up_grid(device)
    one = cc.array([0], dtype=cc.int32, device=device)

    with pytest.raises(cc.ArgumentError):
        grid[cc.array([0.0], dtype=cc.float32, device=device)]
    with pytest.raises(cc.ArgumentError):
        cc.indexedarray(grid, grid)
    with pytest.raises(cc.ArgumentError):
        cc.indexedarray(grid, [one, one, one])
    with pytest.raises(cc.ArgumentError):
        grid[one].assign(grid)

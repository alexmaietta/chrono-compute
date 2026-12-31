# SPDX-License-Identifier: BSD-3-Clause
import numpy as np
import pytest

import chrono_compute as cc


def test_round_trips_numpy_values(device: cc.Device) -> None:
    values = np.array([[1.5, -2.0], [3.25, 4.0]], dtype=np.float32)
    array = cc.array(values, device=device)

    assert array.dtype is cc.float32
    assert array.shape == (2, 2)
    assert array.strides == (8, 4)
    np.testing.assert_array_equal(array.numpy(), values)


def test_groups_the_last_axis_into_vector_elements(device: cc.Device) -> None:
    array = cc.array([[1, 2, 3], [4, 5, 6]], dtype=cc.vec3, device=device)

    assert array.shape == (2,)
    assert array.list() == [cc.vec3(1, 2, 3), cc.vec3(4, 5, 6)]
    assert type(array.list()[0]) is cc.vec3


def test_infers_the_dtype_of_an_empty_list_like_numpy(device: cc.Device) -> None:
    empty = cc.array([], device=device)

    assert empty.dtype is cc.float64
    assert empty.shape == (0,)
    assert cc.array([], dtype=cc.int32, device=device).dtype is cc.int32


def test_creates_arrays_from_a_shape_or_another_array(device: cc.Device) -> None:
    ones = cc.ones((2, 3), dtype=cc.int32, device=device)

    assert cc.zeros(4, device=device).list() == [0.0] * 4
    assert ones.list() == [1] * 6
    assert cc.full(3, (1, 2, 3, 4), dtype=cc.vec4, device=device).list() == [[1, 2, 3, 4]] * 3
    assert cc.empty_like(ones).shape == (2, 3)
    assert cc.zeros_like(ones).list() == [0] * 6
    assert cc.ones_like(ones).dtype is cc.int32
    assert cc.full_like(ones, 7).list() == [7] * 6


def test_fill_zero_and_assign_overwrite_values(device: cc.Device) -> None:
    array = cc.zeros(3, dtype=cc.uint8, device=device)

    array.fill(9)
    assert array.list() == [9, 9, 9]

    array.assign([1, 2, 3])
    assert array.list() == [1, 2, 3]

    array.zero()
    assert array.list() == [0, 0, 0]


def test_reads_one_item(device: cc.Device) -> None:
    grid = cc.array([[1, 2, 3], [4, 5, 6]], dtype=cc.int32, device=device)
    points = cc.array([[0, 1, 2], [3, 4, 5]], dtype=cc.vec3, device=device)

    assert grid.flatten().read_item(4) == 5
    assert list(points.read_item(1)) == [3, 4, 5]
    with pytest.raises(cc.ArgumentError):
        points.read_item(2)


def test_copies_between_arrays_and_numpy(device: cc.Device) -> None:
    array = cc.zeros(4, dtype=cc.int32, device=device)
    cc.copy(array, np.array([7, 8, 9], dtype=np.int32), 1, 1, 2)
    assert array.list() == [0, 8, 9, 0]

    host = np.full(3, -1, dtype=np.int32)
    cc.copy(host, array, 0, 1, 2)
    np.testing.assert_array_equal(host, [8, 9, -1])

    cc.copy(host, array, count=0)
    cc.copy(array, host, count=0)
    cc.copy(array, cc.ones_like(array), count=0)
    np.testing.assert_array_equal(host, [8, 9, -1])
    assert array.list() == [0, 8, 9, 0]

    clone = cc.clone(array)
    cc.copy(array, cc.ones_like(array))
    assert clone.list() == [0, 8, 9, 0]


def test_rejects_mismatched_copies_and_assignments(device: cc.Device) -> None:
    array = cc.zeros(2, dtype=cc.int32, device=device)

    with pytest.raises(cc.ArgumentError):
        cc.copy(array, cc.zeros(2, dtype=cc.float32, device=device))
    with pytest.raises(cc.ArgumentError):
        cc.copy(np.zeros(2, dtype=np.float32), array)
    with pytest.raises(cc.ArgumentError):
        cc.copy(array, np.zeros(2, dtype=np.int32), 1)
    with pytest.raises(cc.ArgumentError):
        array.assign([1, 2, 3])


def test_indexes_rows_and_slices_columns_as_views(device: cc.Device) -> None:
    grid = cc.array(np.arange(12, dtype=np.int32).reshape(3, 4), device=device)
    column = grid[:, 2]

    assert grid[1].list() == [4, 5, 6, 7]
    assert grid[-1, 1::2].list() == [9, 11]
    assert column.list() == [2, 6, 10]
    assert column.strides == (16,)
    assert column.offset == 8
    assert not column.is_contiguous
    assert grid[::2, :].shape == (2, 4)


def test_writes_through_strided_views(device: cc.Device) -> None:
    grid = cc.zeros((2, 3), dtype=cc.int32, device=device)

    grid[:, 0].fill(7)
    grid[:, 1].assign([1, 2])
    cc.copy(grid[:, 2], cc.array([5, 6], dtype=cc.int32, device=device))

    np.testing.assert_array_equal(grid.numpy(), [[7, 1, 5], [7, 2, 6]])


def test_transposes_without_copying_until_made_contiguous(device: cc.Device) -> None:
    grid = cc.array(np.arange(6, dtype=np.float32).reshape(2, 3), device=device)
    transposed = grid.transpose()
    copy = transposed.contiguous()

    assert transposed.ptr == grid.ptr
    assert transposed.strides == (4, 12)
    assert copy.is_contiguous
    np.testing.assert_array_equal(copy.numpy(), np.arange(6).reshape(2, 3).T)
    assert grid.transpose((0, 1)).is_contiguous


def test_views_a_buffer_through_strides_and_an_offset(device: cc.Device) -> None:
    values = cc.array(np.arange(8, dtype=np.int32), device=device)
    view = cc.array(values.buffer, cc.int32, (2, 2), strides=(16, 8), offset=4)

    assert view.list() == [1, 3, 5, 7]


def test_rejects_item_indexing_and_slices_outside_an_axis(device: cc.Device) -> None:
    grid = cc.zeros((2, 3), dtype=cc.int32, device=device)

    with pytest.raises(cc.ArgumentError):
        grid[1, 2]
    with pytest.raises(cc.ArgumentError):
        grid[0:3]
    with pytest.raises(cc.ArgumentError):
        grid[::0]


def test_reshapes_flattens_and_views_without_copying(device: cc.Device) -> None:
    flat = cc.array(np.arange(12, dtype=np.float32), device=device)

    grid = flat.reshape((4, -1))
    points = grid.view(cc.vec3)

    assert (grid.shape, grid.ndim, len(grid)) == ((4, 3), 2, 4)
    assert points.shape == (4,)
    assert points.numpy()[1].tolist() == [3.0, 4.0, 5.0]
    assert points.view(cc.float32).flatten().numpy().tolist() == flat.numpy().tolist()


def test_describes_itself_and_refuses_implicit_numpy_conversion(device: cc.Device) -> None:
    values = cc.array(np.array([1, 2], dtype=np.int32), device=device)

    assert repr(values) == f"array(shape=(2,), dtype=int32, device={device.alias})"
    assert str(values) == "[1 2]"
    with pytest.raises(TypeError):
        np.asarray(values)


def test_steps_backward_through_axes(device: cc.Device) -> None:
    values = np.arange(12, dtype=np.float32).reshape(3, 4)
    grid = cc.array(values, device=device)
    flipped = grid[::-1, 3::-2]

    assert flipped.strides == (-16, -8)
    np.testing.assert_array_equal(flipped.numpy(), values[::-1, 3::-2])
    np.testing.assert_array_equal(
        cc.utils.array_sum(flipped, axis=1).numpy(), values[::-1, 3::-2].sum(axis=1, keepdims=True)
    )

    grid[0, ::-1].assign([10, 20, 30, 40])
    assert grid[0].list() == [40.0, 30.0, 20.0, 10.0]


def test_moves_arrays_between_devices(device: cc.Device) -> None:
    others = [d for d in cc.get_devices() if d != device]
    if not others:
        pytest.skip("needs a second device")

    values = np.arange(6, dtype=np.float32).reshape(2, 3)
    grid = cc.array(values, device=device)
    moved = grid.to(others[0].alias)
    flipped = cc.clone(grid[:, ::-1], device=others[0])
    target = cc.zeros((3, 2), dtype=cc.float32, device=others[0])

    cc.copy(target.transpose(), grid)

    assert grid.to(device).ptr == grid.ptr
    assert moved.device == others[0]
    np.testing.assert_array_equal(moved.numpy(), values)
    np.testing.assert_array_equal(flipped.numpy(), values[:, ::-1])
    np.testing.assert_array_equal(target.numpy(), values.T)

# SPDX-License-Identifier: BSD-3-Clause
import numpy as np
import pytest

import chrono_compute as cc


def test_shapes_math_elements_like_warp() -> None:
    assert cc.float32.dtype.shape == ()
    assert cc.vec3i.dtype.shape == (3,)
    assert cc.mat33.dtype.shape == (3, 3)
    assert cc.quat.dtype.shape == (4,)
    assert cc.transform.dtype.shape == (7,)
    assert cc.mat44.dtype.size == 64
    assert cc.DataType(cc.ScalarType.UINT8, cc.ElementKind.STRUCT, 12).shape == ()


def test_declares_value_types_as_classes_carrying_their_dtype() -> None:
    assert issubclass(cc.vec3, cc.ValueType)
    assert cc.types.vec3 is cc.vec3
    assert cc.vec3.__name__ == "vec3"
    assert cc.vec3.dtype == cc.DataType(cc.ScalarType.FLOAT32, cc.ElementKind.VECTOR, 3)


def test_tells_apart_types_with_the_same_components() -> None:
    assert cc.quat.dtype != cc.vec4.dtype
    assert cc.mat22.dtype != cc.vec4.dtype
    assert repr(cc.quat.dtype) == "DataType(quat)"


def test_round_trips_matrices_through_numpy(device: cc.Device) -> None:
    values = np.arange(18, dtype=np.float32).reshape(2, 3, 3)
    array = cc.array(values, dtype=cc.mat33, device=device)

    assert array.shape == (2,)
    np.testing.assert_array_equal(array.numpy(), values)
    assert array.list()[1][2] == [15.0, 16.0, 17.0]


def test_reads_bfloat16_values_as_floats(device: cc.Device) -> None:
    third = 0.333984375
    weights = cc.array([1.5, 1 / 3], dtype=cc.bfloat16, device=device)

    assert weights.numpy().dtype == np.float32
    assert weights.list() == [1.5, third]
    assert cc.full(2, 1 / 3, dtype=cc.bfloat16, device=device).list() == [third] * 2
    assert cc.bfloat16(1 / 3).value == third
    assert cc.bfloat16.dtype.size == 2


def test_fills_transforms_and_quaternions(device: cc.Device) -> None:
    pose = (1, 2, 3, 0, 0, 0, 1)

    assert cc.full(2, pose, dtype=cc.transform, device=device).list() == [list(pose)] * 2
    assert cc.ones(1, dtype=cc.quat, device=device).list() == [[1.0] * 4]


def test_rejects_values_without_the_element_axes(device: cc.Device) -> None:
    with pytest.raises(cc.ArgumentError):
        cc.array(np.zeros((2, 3), dtype=np.float32), dtype=cc.mat33, device=device)


def test_rejects_ones_of_struct_elements(device: cc.Device) -> None:
    record = cc.DataType(cc.ScalarType.UINT8, cc.ElementKind.STRUCT, 12)

    with pytest.raises(cc.ArgumentError):
        cc.ones(2, dtype=record, device=device)


def test_round_trips_structs_without_fields_as_raw_records(device: cc.Device) -> None:
    record = cc.DataType(cc.ScalarType.UINT8, cc.ElementKind.STRUCT, 12)
    array = cc.zeros(2, dtype=record, device=device)
    values = np.frombuffer(bytes(range(24)), dtype=array.numpy().dtype)

    array.assign(values)

    assert record.fields == []
    assert cc.DataType(array.dtype) == record
    assert array.numpy().shape == (2,)
    assert array.numpy().tobytes() == bytes(range(24))


def test_exports_every_warp_variant() -> None:
    assert cc.bool.dtype.size == 1
    assert cc.float16.dtype.size == 2
    assert cc.vec4ub.dtype.shape == (4,)
    assert cc.vec3d.dtype.size == 24
    assert cc.mat33h.dtype.shape == (3, 3)
    assert cc.quatd.dtype.size == 32
    assert cc.transformd.dtype.shape == (7,)
    assert cc.spatial_vector.dtype.shape == (6,)
    assert cc.spatial_matrixd.dtype.shape == (6, 6)
    assert cc.vec3f is cc.vec3


def test_builds_vectors_and_matrices_of_any_shape() -> None:
    assert cc.DataType(cc.vector(5, cc.float64)).shape == (5,)
    assert cc.DataType(cc.matrix((2, 3), cc.float32)).shape == (2, 3)
    assert cc.vector(5, cc.float64) is cc.vector(5, cc.float64)
    assert cc.vector(3, cc.float32) is cc.vec3
    assert cc.vector(6, cc.float32) is cc.spatial_vector

    with pytest.raises(cc.ArgumentError):
        cc.vector(0, cc.float32)


def test_takes_python_types_as_dtypes(device: cc.Device) -> None:
    assert cc.zeros(2, dtype=float, device=device).dtype is cc.float32
    assert cc.zeros(2, dtype=int, device=device).dtype is cc.int32
    assert cc.zeros(2, dtype=bool, device=device).dtype is cc.bool
    assert cc.DataType(cc.vec3) == cc.vec3.dtype

    with pytest.raises(TypeError):
        cc.zeros(2, dtype=str, device=device)


def test_round_trips_bools_halves_and_wide_elements(device: cc.Device) -> None:
    flags = cc.array(np.array([True, False]), device=device)
    halves = cc.array(np.array([1.5, -0.25], dtype=np.float16), device=device)
    identities = cc.full(2, np.eye(4), dtype=cc.mat44d, device=device)

    assert flags.dtype is cc.bool
    assert flags.list() == [True, False]
    np.testing.assert_array_equal(halves.numpy(), [1.5, -0.25])
    np.testing.assert_array_equal(identities.numpy(), [np.eye(4)] * 2)


def test_launches_kernels_on_double_and_byte_vectors(device: cc.Device) -> None:
    module = cc.Module(
        """
#include "chrono_compute/runtime/types/ArrayView.h"
#include "chrono_compute/runtime/types/Vector.h"

[shader("compute")]
[numthreads(1, 1, 1)]
void Mark(uniform ArrayView<Vec3d> points, uniform ArrayView<Vec4ub> colors, uniform ArrayView<Bool> seen)
{
    points[0] = points[0] * 2.0;
    colors[0] = Vec4ub(1, 2, 3, 4);
    seen[0] = true;
}
"""
    )
    points = cc.array([[1, 2, 3]], dtype=cc.vec3d, device=device)
    colors = cc.zeros(1, dtype=cc.vec4ub, device=device)
    seen = cc.zeros(1, dtype=cc.bool, device=device)

    cc.launch(module.get_kernel("Mark"), 1, inputs=[points, colors, seen])

    assert points.list() == [[2.0, 4.0, 6.0]]
    assert colors.list() == [[1, 2, 3, 4]]
    assert seen.list() == [True]


def test_defines_structs_from_members() -> None:
    members = [cc.StructMember("first", cc.vec3), cc.StructMember("second", cc.float64)]
    pair = cc.define_struct("Pair", members)

    assert pair.name == "Pair"
    assert [field.offset for field in pair.fields] == [0, 16]
    assert pair.size == 24
    assert pair == cc.define_struct("Pair", members)

    with pytest.raises(cc.ArgumentError):
        cc.define_struct("Pair", [])


def test_keys_dictionaries_by_dtype() -> None:
    sizes = {cc.vec3.dtype: 12, cc.quat.dtype: 16}

    assert sizes[cc.DataType(cc.vector(3, cc.float32))] == 12
    assert sizes[cc.quat.dtype] == 16

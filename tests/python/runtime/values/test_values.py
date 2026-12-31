# SPDX-License-Identifier: BSD-3-Clause
import copy
import pickle

import numpy as np
import pytest

import chrono_compute as cc

KERNELS = """
#include "chrono_compute/runtime/types/ArrayView.h"
#include "chrono_compute/runtime/types/Transform.h"

[shader("compute")]
[numthreads(64, 1, 1)]
void Place(uniform ArrayView<Vec3> points,
           uniform Transform pose,
           uint3 thread: SV_DispatchThreadID)
{
    int i = int(thread.x);
    if (i < points.shape[0])
        points[i] = TransformPoint(pose, points[i]);
}

[shader("compute")]
[numthreads(1, 1, 1)]
void Weigh(uniform ArrayView<BFloat16> weights, uniform BFloat16 factor)
{
    weights[0] = float(weights[0]) * float(factor);
}

[shader("compute")]
[numthreads(64, 1, 1)]
void Scale<T : IArithmetic>(uniform ArrayView<T> values,
                            uniform T factor,
                            uint3 thread: SV_DispatchThreadID)
{
    int i = int(thread.x);
    if (i < values.shape[0])
        values[i] = values[i] * factor;
}
"""


def test_starts_values_at_zero_and_transforms_at_identity() -> None:
    assert cc.vec3().tolist() == [0.0, 0.0, 0.0]
    assert cc.quat().tolist() == [0.0] * 4
    assert cc.transform().tolist() == [0.0] * 6 + [1.0]
    assert cc.int32().value == 0
    assert cc.bool().value is False


def test_fills_every_component_from_one() -> None:
    assert cc.vec3(5).tolist() == [5.0] * 3
    assert cc.mat22(2).tolist() == [[2.0, 2.0], [2.0, 2.0]]


def test_flattens_components_from_values_and_sequences() -> None:
    rows = [[1.0, 2.0], [3.0, 4.0]]

    assert cc.vec3([1, 2, 3]).tolist() == [1.0, 2.0, 3.0]
    assert cc.vec3(np.arange(3)).tolist() == [0.0, 1.0, 2.0]
    assert cc.mat22(1, 2, 3, 4).tolist() == rows
    assert cc.mat22(cc.vec2(1, 2), cc.vec2(3, 4)).tolist() == rows
    assert cc.mat22(rows).tolist() == rows
    assert cc.transform(cc.vec3(1, 2, 3), cc.quat(0, 0, 0, 1)).tolist() == [1, 2, 3, 0, 0, 0, 1]


def test_rejects_a_wrong_component_count() -> None:
    with pytest.raises(cc.ArgumentError, match="vec3 takes 3 components, or one to fill them all"):
        cc.vec3(1, 2)
    with pytest.raises(cc.ArgumentError, match="transform.p takes 3 components"):
        cc.transform().p = (1, 2)


def test_rejects_floats_and_out_of_range_integers() -> None:
    with pytest.raises(cc.ArgumentError, match="vec3i can't hold 1.5 in its int32 components"):
        cc.vec3i(1.5, 2, 3)
    with pytest.raises(cc.ArgumentError, match="int8 can't hold 300"):
        cc.int8(300)


def test_reads_and_writes_components_by_index() -> None:
    value = cc.vec3i(1, 2, 3)

    value[0] = 7
    value[-1] = 9

    assert (value[0], value[1], value[2]) == (7, 2, 9)
    assert len(value) == 3
    assert list(value) == [7, 2, 9]
    with pytest.raises(cc.IndexError):
        value[3]


def test_reads_matrix_rows_and_cells() -> None:
    matrix = cc.mat22(1, 2, 3, 4)

    matrix[0] = (5, 6)
    matrix[1, 0] = 8

    assert matrix[0] == cc.vec2(5, 6)
    assert type(matrix[0]) is cc.vec2
    assert matrix[-1, -1] == 4.0
    assert list(matrix) == [cc.vec2(5, 6), cc.vec2(8, 4)]
    assert len(matrix) == 2


def test_names_vector_and_transform_parts() -> None:
    point = cc.vec4(1, 2, 3, 4)
    pose = cc.transform()

    point.y = 7
    pose.p = (1, 2, 3)

    assert (point.x, point.y, point.z, point.w) == (1.0, 7.0, 3.0, 4.0)
    assert pose.p == cc.vec3(1, 2, 3)
    assert type(pose.q) is cc.quat
    assert type(cc.transformd().p) is cc.vec3d
    assert not hasattr(cc.vec2(), "z")


def test_compares_against_values_and_sequences() -> None:
    value = cc.vec3(1, 2, 3)

    assert value == cc.vec3(1, 2, 3)
    assert value == cc.vec3d(1, 2, 3)
    assert value == [1, 2, 3]
    assert value == np.array([1, 2, 3])
    assert value != (1, 2, 4)
    with pytest.raises(TypeError):
        hash(value)


def test_converts_to_numpy_with_the_element_shape() -> None:
    assert np.asarray(cc.vec3h(1, 2, 3)).dtype == np.float16
    assert np.asarray(cc.mat22(1, 2, 3, 4)).shape == (2, 2)
    assert np.asarray(cc.vec2(1, 2), dtype=np.float64).dtype == np.float64
    assert np.array([cc.vec3(), cc.vec3()]).shape == (2, 3)


def test_prints_values_by_class() -> None:
    assert repr(cc.vec3(1, 2, 3)) == "vec3([1.0, 2.0, 3.0])"
    assert repr(cc.vec3f(1, 2, 3)) == "vec3([1.0, 2.0, 3.0])"
    assert repr(cc.mat22(1, 2, 3, 4)) == "mat22([[1.0, 2.0], [3.0, 4.0]])"
    assert repr(cc.uint8(255)) == "uint8(255)"


def test_copies_and_pickles_values() -> None:
    value = cc.mat22(1, 2, 3, 4)
    copied = copy.copy(value)

    copied[0, 0] = 9

    assert value[0, 0] == 1.0
    assert pickle.loads(pickle.dumps(value)) == value
    assert type(copy.deepcopy(value)) is cc.mat22


def test_reads_scalars_as_python_numbers() -> None:
    scalar = cc.float32(1.5)

    scalar.value = 0.5

    assert float(scalar) == 0.5
    assert ["a", "b", "c"][cc.int32(1)] == "b"
    assert int(cc.uint64(2**64 - 1)) == 2**64 - 1
    assert bool(cc.bool(True))
    assert cc.float16(0.1).value == float(np.float16(0.1))


def test_serves_as_a_class_field_defaulting_to_itself() -> None:
    class Holder:
        offset = cc.vec3(1, 2, 3)
        scale = cc.float32(2)

    holder = Holder()
    holder.offset[0] = 9
    holder.scale = 1.1

    assert holder.offset == [9, 2, 3]
    assert Holder.offset == [1, 2, 3]
    assert holder.scale == float(np.float32(1.1))
    with pytest.raises(cc.ArgumentError, match="vec3 takes 3 components"):
        holder.offset = (1, 2)


def test_refuses_instance_access_without_a_field_name() -> None:
    with pytest.raises(cc.ArgumentError, match="This vec3 isn't a class field"):
        cc.vec3().__get__(object())


def test_keeps_the_bases_abstract() -> None:
    with pytest.raises(TypeError):
        cc.ValueType()
    with pytest.raises(cc.ArgumentError, match="FloatVector is a base of value types"):
        cc.FloatVector(1)


def test_builds_arrays_from_values(device: cc.Device) -> None:
    points = cc.array([cc.vec3(1, 2, 3), cc.vec3(4, 5, 6)], device=device)
    poses = cc.full(2, cc.transform(), dtype=cc.transform, device=device)

    assert points.dtype is cc.vec3
    assert points.list() == [[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]]
    assert poses.list() == [[0.0] * 6 + [1.0]] * 2
    assert cc.array([cc.int8(1), cc.int8(2)], device=device).dtype is cc.int8


def test_passes_values_as_kernel_arguments(device: cc.Device) -> None:
    module = cc.Module(KERNELS)
    points = cc.array([cc.vec3(1, 0, 0)], device=device)
    doubles = cc.array([1.5, -2.0], dtype=cc.float64, device=device)
    shift = cc.transform(cc.vec3(0, 0, 5), cc.quat(0, 0, 0, 1))

    cc.launch(module.get_kernel("Place"), 1, inputs=[points, shift])
    cc.launch(module.get_kernel("Scale"), 2, inputs=[doubles, cc.float64(2)])

    assert points.list() == [[1.0, 0.0, 5.0]]
    assert doubles.list() == [3.0, -4.0]


def test_passes_bfloat16_to_kernels(device: cc.Device) -> None:
    weights = cc.array([1.5], dtype=cc.bfloat16, device=device)
    weigh = cc.Module(KERNELS).get_kernel("Weigh")

    cc.launch(weigh, 1, [weights, 3], stream=device.stream)
    cc.launch(weigh, 1, [weights, cc.bfloat16(2)], stream=device.stream)

    assert weights.list() == [9.0]

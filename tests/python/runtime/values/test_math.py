# SPDX-License-Identifier: BSD-3-Clause
import math

import pytest

import chrono_compute as cc


def test_combines_vectors_in_their_own_type() -> None:
    a = cc.vec3(1.0, 2.0, 2.0)
    b = cc.vec3(0.0, 4.0, -1.0)

    assert cc.dot(a, b) == 6.0
    assert cc.length(a) == 3.0
    assert cc.normalize(a).tolist() == pytest.approx([1 / 3, 2 / 3, 2 / 3], abs=1e-6)
    assert cc.cross(a, b).tolist() == [-10.0, 1.0, 4.0]
    assert cc.min(a, b).tolist() == [0.0, 2.0, -1.0]
    assert cc.max(a, b).tolist() == [1.0, 4.0, 2.0]
    assert cc.lerp(a, b, 0.5).tolist() == [0.5, 3.0, 0.5]
    assert isinstance(cc.normalize(cc.vec4d(1.0, 0.0, 0.0, 0.0)), cc.vec4d)


def test_blends_and_converts_plain_numbers() -> None:
    assert cc.lerp(2.0, 6.0, 0.25) == 3.0
    assert cc.degrees(math.pi) == pytest.approx(180.0)
    assert cc.radians(90.0) == pytest.approx(0.5 * math.pi)


def test_turns_and_blends_rotations() -> None:
    quarter = cc.quat_from_axis_angle(cc.vec3(0.0, 0.0, 1.0), 0.5 * math.pi)
    half_way = cc.quat_slerp(cc.quat_identity(), quarter, 0.5)
    axis, angle = cc.quat_to_axis_angle(half_way)

    assert cc.quat_rotate(quarter, cc.vec3(1.0, 0.0, 0.0)).tolist() == pytest.approx(
        [0, 1, 0], abs=1e-6
    )
    assert cc.quat_rotate_inverse(quarter, cc.vec3(0.0, 1.0, 0.0)).tolist() == pytest.approx(
        [1, 0, 0], abs=1e-6
    )
    assert axis.tolist() == pytest.approx([0, 0, 1], abs=1e-6)
    assert angle == pytest.approx(0.25 * math.pi)
    assert cc.quat_dot(quarter, quarter) == pytest.approx(1.0)
    assert cc.quat_to_rpy(quarter).tolist() == pytest.approx([0, 0, 0.5 * math.pi], abs=1e-6)
    rebuilt = cc.quat_from_matrix(cc.quat_to_matrix(quarter))
    assert abs(cc.quat_dot(rebuilt, quarter)) == pytest.approx(1.0)


def test_moves_points_with_transforms() -> None:
    pose = cc.transform((1.0, 2.0, 3.0), (0.0, 0.0, 1.0, 0.0))
    point = cc.vec3(1.0, 0.0, 0.0)

    moved = cc.transform_point(pose, point)

    assert moved.tolist() == pytest.approx([0, 2, 3], abs=1e-6)
    assert cc.transform_vector(pose, point).tolist() == pytest.approx([-1, 0, 0], abs=1e-6)
    assert cc.transform_point(cc.transform_inverse(pose), moved).tolist() == pytest.approx(
        point.tolist()
    )
    assert cc.transform_from_matrix(cc.transform_to_matrix(pose)).p == pose.p


def test_makes_identities_of_either_precision() -> None:
    assert cc.quat_identity().tolist() == [0.0, 0.0, 0.0, 1.0]
    assert isinstance(cc.quat_identity(cc.float64), cc.quatd)
    assert isinstance(cc.transform_identity(dtype=cc.float64), cc.transformd)
    with pytest.raises(cc.ArgumentError, match="float32 or float64"):
        cc.quat_identity(cc.int32)

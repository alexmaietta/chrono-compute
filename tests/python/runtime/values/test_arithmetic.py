# SPDX-License-Identifier: BSD-3-Clause
import pytest

import chrono_compute as cc


def test_adds_and_subtracts_values_of_one_class() -> None:
    first = cc.vec3(1, 2, 3)
    second = cc.vec3(4, 5, 6)

    assert first + second == cc.vec3(5, 7, 9)
    assert first - second == cc.vec3(-3, -3, -3)
    assert -first == cc.vec3(-1, -2, -3)
    assert type(+first) is cc.vec3
    with pytest.raises(TypeError):
        first + cc.vec3d(1, 1, 1)  # type: ignore[operator]
    with pytest.raises(TypeError):
        first + [1, 1, 1]  # type: ignore[operator]


def test_scales_by_numbers_on_either_side() -> None:
    value = cc.vec3(1, 2, 4)

    assert value * 2 == cc.vec3(2, 4, 8)
    assert 2 * value == cc.vec3(2, 4, 8)
    assert value / 2 == cc.vec3(0.5, 1, 2)
    assert 4 / value == cc.vec3(4, 2, 1)
    assert value * cc.float32(0.5) == cc.vec3(0.5, 1, 2)
    with pytest.raises(TypeError):
        value * value  # type: ignore[operator]


def test_divides_integer_values_like_kernels() -> None:
    value = cc.vec3i(4, -5, 6)

    assert value / 2 == cc.vec3i(2, -2, 3)
    assert value % 4 == cc.vec3i(0, -1, 2)
    with pytest.raises(TypeError):
        value * 2.5  # type: ignore[operator]


def test_raises_on_division_by_zero() -> None:
    with pytest.raises(ZeroDivisionError):
        cc.vec3(1, 2, 3) / 0
    with pytest.raises(ZeroDivisionError):
        1 / cc.vec2(0, 1)
    with pytest.raises(ZeroDivisionError):
        cc.vec2i(1, 2) % 0


def test_multiplies_matrices_with_matrices_and_vectors() -> None:
    matrix = cc.mat22(1, 2, 3, 4)
    wide = cc.matrix((2, 3), cc.float32)(1, 2, 3, 4, 5, 6)

    assert matrix @ matrix == cc.mat22(7, 10, 15, 22)
    assert matrix * matrix == matrix @ matrix
    assert matrix @ cc.vec2(1, 1) == cc.vec2(3, 7)
    assert cc.vec2(1, 1) @ matrix == cc.vec2(4, 6)
    assert type(wide @ cc.vec3(1, 1, 1)) is cc.vec2
    assert matrix * 2 == cc.mat22(2, 4, 6, 8)
    with pytest.raises(cc.ArgumentError, match="mat22 @ vec3 doesn't fit"):
        matrix @ cc.vec3()


def test_composes_rotations_and_transforms() -> None:
    half_turn = cc.quat(0, 0, 0.7071068, 0.7071068)
    pose = cc.transform(cc.vec3(1, 2, 3), half_turn)

    assert (half_turn * half_turn).tolist() == pytest.approx([0, 0, 1, 0], abs=1e-6)
    assert (pose * pose).tolist() == pytest.approx([-1, 3, 6, 0, 0, 1, 0], abs=1e-6)
    assert half_turn * 2 == cc.quat(0, 0, 1.4142136, 1.4142136)
    with pytest.raises(TypeError):
        half_turn * cc.quatd()  # type: ignore[operator]


def test_does_arithmetic_on_scalars_as_python_numbers() -> None:
    assert cc.float32(1.5) + cc.float32(2) == 3.5
    assert type(1 + cc.int32(2)) is int
    assert cc.int32(3) / 2 == 1.5
    assert -cc.float32(1.5) == -1.5

# SPDX-License-Identifier: BSD-3-Clause
import chrono_compute_test_extension as extension
import pytest

import chrono_compute as cc


def test_returns_values_of_the_matching_class() -> None:
    pose = cc.transformd(cc.vec3d(1, 2, 3), cc.quatd(0, 0, 1, 0))

    echoed = extension.echo_transformd(pose)

    assert type(echoed) is cc.transformd
    assert echoed == pose


def test_keeps_every_bit_of_half_values() -> None:
    matrix = cc.mat22h(0.1, -2.5, 65504, 6e-8)

    echoed = extension.echo_mat22h(matrix)

    assert type(echoed) is cc.mat22h
    assert echoed.tolist() == matrix.tolist()


def test_converts_what_the_class_constructor_takes() -> None:
    assert extension.echo_vec3d((1, 2, 3)) == cc.vec3d(1, 2, 3)
    assert extension.echo_vec3d(cc.vec3(1, 2, 3)) == cc.vec3d(1, 2, 3)
    with pytest.raises(TypeError):
        extension.echo_vec3d((1, 2))


def test_finds_the_class_of_any_dtype() -> None:
    assert extension.find_dtype_class(cc.vec3) is cc.vec3
    assert extension.find_dtype_class(cc.vector(5, cc.float32)) is cc.vector(5, cc.float32)

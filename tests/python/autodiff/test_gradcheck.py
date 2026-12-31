# SPDX-License-Identifier: BSD-3-Clause
import pytest

import chrono_compute as cc

KERNELS = """
#include "chrono_compute/runtime/array/GradArrayView.h"

[Differentiable]
[shader("compute")]
[numthreads(64, 1, 1)]
void Cube(uniform GradArrayView<float> values,
          uniform GradArrayView<float> cubes,
          uint3 thread: SV_DispatchThreadID)
{
    int i = int(thread.x);
    if (i < Length(values))
        cubes[i] = values[i] * values[i] * values[i];
}
"""


@pytest.fixture(scope="module")
def cube() -> cc.Kernel:
    return cc.Module(KERNELS).get_kernel("Cube")


def test_accepts_functions_with_one_or_several_outputs(cube: cc.Kernel) -> None:
    values = cc.array([1.0, -2.0], dtype=cc.float32, requires_grad=True)

    def raise_to_powers(array: cc.array) -> list[cc.array]:
        cubes = cc.zeros(2, requires_grad=True)
        cc.launch(cube, 2, inputs=[array, cubes])
        return [array, cubes]

    assert cc.autodiff.gradcheck(raise_to_powers, [values])
    assert cc.autodiff.gradcheck(lambda array: raise_to_powers(array)[1], [values], eps=5e-3)


def test_catches_an_overwritten_value(cube: cc.Kernel) -> None:
    values = cc.array([1.0, -2.0], dtype=cc.float32, requires_grad=True)

    def cube_in_place(array: cc.array) -> cc.array:
        cubes = cc.clone(array)
        cc.launch(cube, 2, inputs=[cubes, cubes])
        return cubes

    with pytest.raises(cc.autodiff.GradientError, match="1 of 4 derivatives differ"):
        cc.autodiff.gradcheck(cube_in_place, [values])

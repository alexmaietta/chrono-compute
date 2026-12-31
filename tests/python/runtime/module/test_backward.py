# SPDX-License-Identifier: BSD-3-Clause
import pytest

import chrono_compute as cc

KERNELS = """
#include "chrono_compute/runtime/array/GradArrayView.h"

[Differentiable]
[shader("compute")]
[numthreads(64, 1, 1)]
void Square(uniform GradArrayView<float> values,
            uniform GradArrayView<float> squares,
            uint3 thread: SV_DispatchThreadID)
{
    int i = int(thread.x);
    if (i < Length(values))
        squares[i] = values[i] * values[i];
}

[shader("compute")]
[numthreads(1, 1, 1)]
void Clear(uniform ArrayView<float> values)
{
    values[0] = 0.0f;
}
"""


@pytest.fixture(scope="module")
def module() -> cc.Module:
    return cc.Module(KERNELS)


def test_launches_the_backward_kernel(module: cc.Module, device: cc.Device) -> None:
    square = module.get_kernel("Square")
    values = cc.array([1.0, -2.0, 3.0], dtype=cc.float32, device=device, requires_grad=True)
    squares = cc.zeros(3, device=device).with_grad(cc.ones(3, device=device))

    cc.launch(square, 3, inputs=[values, squares], stream=device.stream)
    cc.launch(square.get_backward(), 3, inputs=[values, squares], stream=device.stream)

    assert values.grad is not None
    assert squares.list() == [1.0, 4.0, 9.0]
    assert values.grad.list() == [2.0, -4.0, 6.0]


def test_tells_differentiable_kernels_apart(module: cc.Module) -> None:
    square = module.get_kernel("Square")
    clear = module.get_kernel("Clear")

    assert square.is_differentiable
    assert [parameter.type.kind for parameter in square.parameters] == [
        cc.ParameterKind.GRAD_ARRAY
    ] * 2
    assert not clear.is_differentiable
    with pytest.raises(cc.ArgumentError):
        clear.get_backward()

# SPDX-License-Identifier: BSD-3-Clause
import pytest

import chrono_compute as cc

SQUARE = """
#include "chrono_compute/runtime/array/GradArrayView.h"

[Differentiable]
[shader("compute")]
[numthreads(1, 1, 1)]
void Square(uniform GradArrayView<float> value, uniform GradArrayView<float> square)
{
    square[0] = value[0] * value[0];
}
"""


@pytest.mark.parametrize("interval", [None, 1])
def test_differentiates_a_checkpointed_run(interval: int | None) -> None:
    square = cc.Module(SQUARE).get_kernel("Square")
    value = cc.array([1.5], dtype=cc.float32, requires_grad=True)
    indices: list[int] = []

    def step(index: int, current: list[cc.array], following: list[cc.array]) -> None:
        indices.append(index)
        cc.launch(square, 1, inputs=[current[0], following[0]])

    tape = cc.Tape()
    with tape:
        (result,) = cc.autodiff.run_checkpointed(step, [value], step_count=3, interval=interval)
    assert indices == [0, 1, 2]
    tape.backward(result)

    assert result.list() == pytest.approx([1.5**8])
    assert value.grad is not None
    assert value.grad.list() == pytest.approx([8 * 1.5**7])

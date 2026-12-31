# SPDX-License-Identifier: BSD-3-Clause
from collections.abc import Callable

import pytest

import chrono_compute as cc

DISTANCE = """
#include "chrono_compute/runtime/array/GradArrayView.h"

[Differentiable]
[shader("compute")]
[numthreads(1, 1, 1)]
void MeasureDistance(uniform GradArrayView<float> value, uniform GradArrayView<float> loss)
{
    loss[0] = (value[0] - 3.0f) * (value[0] - 3.0f);
}
"""


@pytest.mark.parametrize(
    "create",
    [
        lambda params: cc.optim.Adam(params, lr=0.3, betas=(0.7, 0.9), eps=1e-6),
        lambda params: cc.optim.SGD(params, lr=0.1, momentum=0.3, nesterov=True),
    ],
    ids=["adam", "sgd"],
)
def test_minimizes_a_loss(
    create: Callable[[list[cc.array]], cc.optim.Adam | cc.optim.SGD],
) -> None:
    measure_distance = cc.Module(DISTANCE).get_kernel("MeasureDistance")
    value = cc.array([1.0], dtype=cc.float32, requires_grad=True)
    loss = cc.zeros(1, dtype=cc.float32, requires_grad=True)
    optimizer = create([value])

    for _ in range(40):
        tape = cc.Tape()
        with tape:
            cc.launch(measure_distance, 1, inputs=[value, loss])
        tape.backward(loss)
        optimizer.step()
        tape.zero()

    assert value.list() == pytest.approx([3.0], abs=0.05)


def test_steps_with_given_gradients_and_a_new_rate() -> None:
    value = cc.array([1.0], dtype=cc.float32)
    grad = cc.array([2.0], dtype=cc.float32)
    sgd = cc.optim.SGD([value], lr=0.5, momentum=0.5, dampening=0.5, weight_decay=1.0)

    sgd.step([grad])
    assert value.list() == pytest.approx([-0.5])

    sgd.reset()
    sgd.lr = 1.0
    sgd.step([grad])
    assert sgd.lr == 1.0
    assert value.list() == pytest.approx([-2.0])
    assert sgd.params[0].list() == value.list()

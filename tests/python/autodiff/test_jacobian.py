# SPDX-License-Identifier: BSD-3-Clause
import numpy as np

import chrono_compute as cc

SQUARE = "[Differentiable] float Square(float v) { return v * v; }"


def square(values: cc.array) -> cc.array:
    return cc.map("Square", values, source=SQUARE)


def test_jacobian_matches_finite_differences() -> None:
    values = cc.array([1.0, 3.0], dtype=cc.float32, requires_grad=True)

    exact = cc.autodiff.jacobian(square, [values])
    estimated = cc.autodiff.jacobian_fd(square, [values], eps=1e-2)

    np.testing.assert_allclose(exact[0, 0].numpy(), [[2, 0], [0, 6]])
    np.testing.assert_allclose(estimated[0, 0].numpy(), [[2, 0], [0, 6]], atol=1e-2)


def test_checks_a_tape_and_retains_gradients() -> None:
    values = cc.array([2.0], dtype=cc.float32, requires_grad=True)
    middle = cc.zeros(1, requires_grad=True).with_retained_grad()

    with cc.Tape() as tape:
        cc.map("Square", values, source=SQUARE, out=middle)
        loss = square(middle)
    tape.backward(loss)

    assert middle.retains_grad
    assert middle.grad is not None
    assert middle.grad.list() == [8.0]
    assert cc.autodiff.gradcheck_tape(tape)

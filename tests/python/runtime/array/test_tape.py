# SPDX-License-Identifier: BSD-3-Clause
import pytest

import chrono_compute as cc

KERNELS = """
#include "chrono_compute/runtime/array/GradArrayView.h"

[Differentiable]
[shader("compute")]
[numthreads(64, 1, 1)]
void SumSquares(uniform GradArrayView<float> values,
                uniform GradArrayView<float> loss,
                uint3 thread: SV_DispatchThreadID)
{
    int i = int(thread.x);
    if (i < Length(values))
        AtomicAdd(loss, 0, values[i] * values[i]);
}

[shader("compute")]
[numthreads(1, 1, 1)]
void Clear(uniform DevicePointer<float> value)
{
    *value = 0.0f;
}
"""


@pytest.fixture(scope="module")
def module() -> cc.Module:
    return cc.Module(KERNELS)


def list_grad(array: cc.array) -> list[float]:
    assert array.grad is not None
    return array.grad.list()


def test_differentiates_a_loss(module: cc.Module) -> None:
    values = cc.array([1.0, -2.0, 3.0], dtype=cc.float32, requires_grad=True)
    loss = cc.zeros(1, requires_grad=True)

    with cc.Tape() as tape:
        cc.launch(module.get_kernel("SumSquares"), 3, inputs=[cc.clone(values), loss])
    tape.backward(loss)
    assert loss.list() == [14.0]
    assert list_grad(values) == [2.0, -4.0, 6.0]

    tape.zero()
    assert list_grad(values) == [0.0, 0.0, 0.0]

    tape.backward(grads={loss: cc.full(1, 2.0)})
    assert list_grad(values) == [4.0, -8.0, 12.0]

    tape.reset()
    tape.backward(loss)
    assert list_grad(values) == [4.0, -8.0, 12.0]


def test_descends_a_captured_training_step(module: cc.Module) -> None:
    values = cc.array([1.0, -2.0], dtype=cc.float32, requires_grad=True)
    loss = cc.zeros(1, requires_grad=True)

    tape = cc.Tape()
    with cc.ScopedCapture() as capture:
        with tape:
            loss.zero()
            cc.launch(module.get_kernel("SumSquares"), 2, inputs=[values, loss])
        tape.zero()
        tape.backward(loss)
    assert capture.graph is not None
    cc.capture_launch(capture.graph)
    cc.capture_launch(capture.graph)

    assert list_grad(values) == [2.0, -4.0]


def test_reports_overwritten_elements_when_asked(module: cc.Module) -> None:
    values = cc.array([1.0, -2.0], dtype=cc.float32, requires_grad=True)
    loss = cc.zeros(1, requires_grad=True)
    tape = cc.Tape(check_overwrites=True)
    with tape:
        cc.launch(module.get_kernel("SumSquares"), 2, inputs=[values, loss])

    tape.backward(loss)
    assert list_grad(values) == [2.0, -4.0]

    values.detach().fill(3.0)
    with pytest.raises(cc.OverwriteError, match=r"Element \[0\] of values of SumSquares"):
        tape.backward(loss)


def test_calls_recorded_functions(module: cc.Module) -> None:
    calls: list[str] = []
    values = cc.ones(1, requires_grad=True)
    tape = cc.Tape()
    tape.record_func(lambda: calls.append("first"), [values])
    tape.record_func(lambda: calls.append("second"), [values])

    tape.backward(grads={})

    assert calls == ["second", "first"]


def test_refuses_to_lose_gradients(module: cc.Module) -> None:
    values = cc.ones(2, requires_grad=True)
    picked = values[cc.array([1], dtype=cc.int32)]
    tape = cc.Tape()

    with tape:
        with pytest.raises(cc.ArgumentError):
            cc.launch(module.get_kernel("Clear"), 1, inputs=[values])
        with pytest.raises(cc.ArgumentError):
            picked.contiguous()
        cc.launch(module.get_kernel("Clear"), 1, inputs=[values.detach()])
        assert picked.detach().contiguous().list() == [1.0]
        assert picked.list() == [1.0]
        with pytest.raises(cc.ArgumentError), cc.Tape():
            pass
    with pytest.raises(cc.ArgumentError):
        tape.backward()

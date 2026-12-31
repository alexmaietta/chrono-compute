# SPDX-License-Identifier: BSD-3-Clause
from collections.abc import Iterator

import pytest

import chrono_compute as cc

SQUARE = """
#include "chrono_compute/runtime/array/GradArrayView.h"
#include "chrono_compute/runtime/types/Printf.h"

[Differentiable]
[shader("compute")]
[numthreads(64, 1, 1)]
void Square(uniform GradArrayView<float> values,
            uniform GradArrayView<float> squares,
            uint3 thread: SV_DispatchThreadID)
{
    int i = int(thread.x);
    if (i >= Length(values))
        return;

    Printf("%d %g\\n", i, values[i]);
    squares[i] = values[i] * values[i];
}
"""


@pytest.fixture(autouse=True)
def debug_mode() -> Iterator[None]:
    cc.set_kernel_mode(cc.KernelMode.DEBUG)
    yield
    cc.set_kernel_mode(cc.KernelMode.RELEASE)


def test_prints_from_the_forward_pass_only(
    device: cc.Device, capfd: pytest.CaptureFixture[str]
) -> None:
    square = cc.Module(SQUARE).get_kernel("Square")
    values = cc.array([1.0, 2.0], dtype=cc.float32, device=device, requires_grad=True)
    squares = cc.zeros(2, device=device).with_grad(cc.ones(2, device=device))
    device.synchronize()
    capfd.readouterr()

    cc.launch(square, 2, inputs=[values, squares], stream=device.stream)
    device.synchronize()
    assert sorted(capfd.readouterr().out.splitlines()) == ["0 1", "1 2"]

    backward = square.get_backward()
    capfd.readouterr()
    cc.launch(backward, 2, inputs=[values, squares], stream=device.stream)
    device.synchronize()
    assert capfd.readouterr().out == ""
    assert values.grad is not None
    assert values.grad.list() == [2.0, 4.0]

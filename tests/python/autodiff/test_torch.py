# SPDX-License-Identifier: BSD-3-Clause
from typing import Any

import pytest

import chrono_compute as cc

torch: Any = pytest.importorskip("torch")
differentiable: Any = pytest.importorskip("chrono_compute.torch").differentiable

KERNELS = """
#include "chrono_compute/runtime/array/GradArrayView.h"

[Differentiable]
[shader("compute")]
[numthreads(64, 1, 1)]
void Stretch(uniform GradArrayView<Vec3> points,
             uniform GradArrayView<float> stiffness,
             uniform GradArrayView<float> energies,
             uint3 thread: SV_DispatchThreadID)
{
    int i = int(thread.x);
    if (i < Length(points))
        energies[i] = stiffness[0] * dot(points[i], points[i]);
}
"""


@pytest.fixture(scope="module")
def module() -> cc.Module:
    return cc.Module(KERNELS)


@pytest.fixture(params=["cpu", "cuda"])
def tensor_device(request: pytest.FixtureRequest) -> str:
    if request.param == "cuda" and not torch.cuda.is_available():
        pytest.skip("Needs CUDA")
    return str(request.param)


@pytest.fixture
def stretch(module: cc.Module, device: cc.Device) -> Any:
    def run(points: cc.array, stiffness: cc.array) -> cc.array:
        energies = cc.zeros(points.shape[0], device=device, requires_grad=True)
        inputs = [points.view(cc.vec3), stiffness, energies]
        cc.launch(module.get_kernel("Stretch"), points.shape[0], inputs=inputs)
        return energies

    return differentiable(run, device=device)


def measure_energy(points: Any, stiffness: Any) -> Any:
    return stiffness * (points * points).sum(dim=1)


def test_matches_the_gradients_of_torch(stretch: Any, tensor_device: str) -> None:
    points = torch.tensor([[1.0, 2.0, 3.0], [0.0, -1.0, 0.5]], device=tensor_device)
    points.requires_grad_()
    stiffness = torch.tensor([2.0], device=tensor_device, requires_grad=True)

    energies = stretch(torch.sin(points), stiffness)
    expected = measure_energy(torch.sin(points), stiffness)
    grads = torch.autograd.grad((energies**2).sum(), [points, stiffness])
    expected_grads = torch.autograd.grad((expected**2).sum(), [points, stiffness])

    assert energies.device == points.device
    torch.testing.assert_close(energies, expected)
    torch.testing.assert_close(list(grads), list(expected_grads))


def test_repeats_the_backward_pass_with_fresh_gradients(stretch: Any, tensor_device: str) -> None:
    points = torch.ones((4, 3), device=tensor_device, requires_grad=True)
    total = stretch(points, torch.ones(1, device=tensor_device)).sum()

    (first,) = torch.autograd.grad(total, points, retain_graph=True)
    (second,) = torch.autograd.grad(3.0 * total, points)

    torch.testing.assert_close(first, torch.full_like(points, 2.0))
    torch.testing.assert_close(second, torch.full_like(points, 6.0))


def test_skips_gradients_nobody_needs(stretch: Any, tensor_device: str) -> None:
    points = torch.ones((2, 3), device=tensor_device, requires_grad=True)
    stiffness = torch.ones(1, device=tensor_device)

    stretch(points, stiffness).sum().backward()
    with torch.no_grad():
        untracked = stretch(points, stiffness)

    assert stiffness.grad is None
    assert not untracked.requires_grad
    assert not stretch(points.detach(), stiffness).requires_grad


def test_notices_inputs_changed_before_the_backward_pass(stretch: Any, tensor_device: str) -> None:
    points = torch.ones((2, 3), device=tensor_device, requires_grad=True)
    moved = points * 2.0
    total = stretch(moved, torch.ones(1, device=tensor_device)).sum()
    moved.add_(1.0)

    with pytest.raises(RuntimeError, match="modified by an inplace operation"):
        total.backward()


def test_trains_through_kernels(stretch: Any, tensor_device: str) -> None:
    points = torch.eye(3, device=tensor_device)
    stiffness = torch.tensor([5.0], device=tensor_device, requires_grad=True)
    optimizer = torch.optim.SGD([stiffness], lr=0.1)

    for _ in range(60):
        optimizer.zero_grad()
        ((stretch(points, stiffness) - 2.0) ** 2).sum().backward()
        optimizer.step()

    torch.testing.assert_close(stiffness.detach(), torch.tensor([2.0], device=tensor_device))

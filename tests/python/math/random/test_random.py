# SPDX-License-Identifier: BSD-3-Clause
import pytest

import chrono_compute as cc

DRAW = """
#include "chrono_compute/math/random/Distributions.slang"
#include "chrono_compute/math/random/Warps.slang"
#include "chrono_compute/runtime/types/ArrayView.h"

[shader("compute")]
[numthreads(64, 1, 1)]
void Draw(uniform uint seed, uniform ArrayView<Vec3> samples, uint3 thread: SV_DispatchThreadID)
{
    int i = int(thread.x);
    if (i >= samples.shape[0])
        return;

    RandState state = RandInit(seed, uint(i));
    float unit = RandF(state);
    float count = float(Poisson(state, 4.0));
    float radius = length(SampleUnitDisk(state));
    samples[i] = Vec3(unit, count, radius);
}
"""

COUNT = 256


@pytest.fixture(scope="module")
def draw() -> cc.Kernel:
    return cc.Module(DRAW).get_kernel("Draw")


def draw_samples(kernel: cc.Kernel, seed: int, device: cc.Device) -> list[list[float]]:
    samples = cc.zeros(COUNT, dtype=cc.vec3, device=device)
    cc.launch(kernel, COUNT, inputs=[seed, samples])
    return samples.list()


def test_draws_from_a_runtime_kernel(draw: cc.Kernel, device: cc.Device) -> None:
    samples = draw_samples(draw, 7, device)

    assert all(0.0 < unit < 1.0 for unit, _, _ in samples)
    assert all(count == int(count) >= 0 for _, count, _ in samples)
    assert all(radius <= 1.0 + 1e-6 for _, _, radius in samples)
    assert len({unit for unit, _, _ in samples}) == COUNT


def test_repeats_a_seed_and_changes_with_another(draw: cc.Kernel, device: cc.Device) -> None:
    first = draw_samples(draw, 7, device)

    assert draw_samples(draw, 7, device) == first
    assert draw_samples(draw, 8, device) != first

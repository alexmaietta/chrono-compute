# SPDX-License-Identifier: BSD-3-Clause
import pytest

import chrono_compute as cc

SAMPLE_PIXELS = """
#include "chrono_compute/math/noise/PixelSampler.slang"
#include "chrono_compute/runtime/types/ArrayView.h"

[shader("compute")]
[numthreads(8, 8, 1)]
void SamplePixels(uniform uint sample_index,
                  uniform uint sample_count,
                  uniform uint seed,
                  uniform ArrayView<Vec4, 2> samples,
                  uint3 thread: SV_DispatchThreadID)
{
    int x = int(thread.x);
    int y = int(thread.y);
    if (x >= samples.shape[1] || y >= samples.shape[0])
        return;

    PixelSampler sampler = PixelSampler(uint2(x, y), sample_index, sample_count, seed);
    Vec2 lens = sampler.Next2();
    samples[y, x] = Vec4(lens, sampler.Next(), SampleOwenSobol(sample_index, seed).x);
}
"""

SIDE = 16
SAMPLE_COUNT = 2


@pytest.fixture(scope="module")
def sample_pixels() -> cc.Kernel:
    return cc.Module(SAMPLE_PIXELS).get_kernel("SamplePixels")


def sample(kernel: cc.Kernel, sample_index: int, device: cc.Device) -> list[list[float]]:
    samples = cc.zeros((SIDE, SIDE), dtype=cc.vec4, device=device)
    cc.launch(kernel, (SIDE, SIDE), inputs=[sample_index, SAMPLE_COUNT, 3, samples])
    return samples.list()


def test_samples_pixels_from_a_runtime_kernel(sample_pixels: cc.Kernel, device: cc.Device) -> None:
    pixels = sample(sample_pixels, 0, device)

    assert all(0.0 <= value < 1.0 for pixel in pixels for value in pixel)
    assert len({pixel[0] for pixel in pixels}) > SIDE * SIDE // 2
    assert len({pixel[3] for pixel in pixels}) == 1


def test_repeats_a_sample_and_changes_with_another(
    sample_pixels: cc.Kernel, device: cc.Device
) -> None:
    first = sample(sample_pixels, 0, device)

    assert sample(sample_pixels, 0, device) == first
    assert sample(sample_pixels, 1, device) != first

// SPDX-License-Identifier: BSD-3-Clause

#include "chrono_compute/math/noise/GradientNoise.slang"
#include "chrono_compute/math/noise/PixelSampler.slang"
#include "chrono_compute/math/noise/Sequences.slang"
#include "chrono_compute/runtime/types/ArrayView.h"

[shader("compute")]
[numthreads(64, 1, 1)]
void FindSobol(uniform ArrayView<uint> indices, uniform ArrayView<uint, 2> bits, uint3 thread: SV_DispatchThreadID)
{
    int row = int(thread.x);
    if (row >= indices.shape[0])
        return;

    uint2 sobol = FindSobolBits(indices[row]);
    bits[row, 0] = sobol.x;
    bits[row, 1] = sobol.y;
}

[shader("compute")]
[numthreads(1, 1, 1)]
void SampleSequences(uniform ArrayView<Vec2> points)
{
    points[0] = SampleOwenSobol(5u, 9u);
    points[1] = SampleR2(3u);
    points[2] = SampleHammersley(3u, 8u);
    points[3] = Vec2(FindRadicalInverse(5u, 3u), FindRadicalInverse(0xFFFFFFFFu, 2u));
}

[shader("compute")]
[numthreads(8, 8, 1)]
void SamplePixels(uniform uint seed, uniform ArrayView<Vec4, 3> samples, uint3 thread: SV_DispatchThreadID)
{
    int x = int(thread.x);
    int y = int(thread.y);
    int sample_index = int(thread.z);
    if (x >= samples.shape[2] || y >= samples.shape[1] || sample_index >= samples.shape[0])
        return;

    PixelSampler sampler = PixelSampler(uint2(x, y), uint(sample_index), uint(samples.shape[0]), seed);
    Vec2 first = sampler.Next2();
    Vec2 second = sampler.Next2();
    samples[sample_index, y, x] = Vec4(first, second);
}

[shader("compute")]
[numthreads(1, 1, 1)]
void EvaluateNoise(uniform ArrayView<Vec4> points, uniform ArrayView<Vec4> values, uint3 thread: SV_DispatchThreadID)
{
    static const uint seed = 7u;
    int row = int(thread.x);
    Vec4 p = points[row];
    values[4 * row] = Vec4(Noise(seed, p.x), Noise(seed, p.xy), Noise(seed, p.xyz), Noise(seed, p));
    values[4 * row + 1] = Vec4(Pnoise(seed, p.x, 3),
                               Pnoise(seed, p.xy, 3, 4),
                               Pnoise(seed, p.xyz, 3, 4, 5),
                               Pnoise(seed, p, 3, 4, 5, 2));
    values[4 * row + 2] = Vec4(Curlnoise(seed, p.xyz), 0.0f);
    values[4 * row + 3] = Vec4(Curlnoise(seed, p.xy), 0.0f, 0.0f);
}

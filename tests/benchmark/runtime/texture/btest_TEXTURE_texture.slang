// SPDX-License-Identifier: BSD-3-Clause

#include "chrono_compute/math/random/Hash.slang"
#include "chrono_compute/runtime/types/ArrayView.h"
#include "chrono_compute/runtime/types/TextureView.h"

int2 FindPixel(int pixel, int width)
{
    return int2(pixel % width, pixel / width);
}

float2 FindPixelCenter(int pixel, int width)
{
    return (float2(FindPixel(pixel, width)) + 0.5f) / float(width);
}

float2 ScatterCoordinates(int pixel)
{
    uint across = HashPcg(uint(pixel));
    uint down = HashPcg(across);
    return float2(MapBitsToUnit(across), MapBitsToUnit(down));
}

float SumChannels(float4 texel)
{
    return texel.x + texel.y + texel.z + texel.w;
}

[shader("compute")]
[numthreads(64, 1, 1)]
void SampleGrid(uniform Texture2DView texture,
                uniform int width,
                uniform ArrayView<float> sums,
                uint3 thread: SV_DispatchThreadID)
{
    int pixel = int(thread.x);
    if (pixel < Length(sums))
        sums[pixel] = SumChannels(texture.Sample(FindPixelCenter(pixel, width)));
}

[shader("compute")]
[numthreads(64, 1, 1)]
void SampleScattered(uniform Texture2DView texture,
                     uniform ArrayView<float> sums,
                     uint3 thread: SV_DispatchThreadID)
{
    int pixel = int(thread.x);
    if (pixel < Length(sums))
        sums[pixel] = SumChannels(texture.Sample(ScatterCoordinates(pixel)));
}

[shader("compute")]
[numthreads(64, 1, 1)]
void SampleExactGrid(uniform Texture2DView texture,
                     uniform int width,
                     uniform ArrayView<float> sums,
                     uint3 thread: SV_DispatchThreadID)
{
    int pixel = int(thread.x);
    if (pixel < Length(sums))
        sums[pixel] = SumChannels(texture.SampleExact(FindPixelCenter(pixel, width)));
}

[shader("compute")]
[numthreads(64, 1, 1)]
void SampleFootprintGrid(uniform Texture2DView texture,
                         uniform int width,
                         uniform ArrayView<float> sums,
                         uint3 thread: SV_DispatchThreadID)
{
    static const float footprint_texels = 1.5f;
    int pixel = int(thread.x);
    float step = footprint_texels / float(width);
    if (pixel < Length(sums))
        sums[pixel] = SumChannels(
            texture.SampleFootprint(FindPixelCenter(pixel, width), float2(step, 0.0f), float2(0.0f, step)));
}

[shader("compute")]
[numthreads(64, 1, 1)]
void LoadGrid(uniform Texture2DView texture,
              uniform ArrayView<float> sums,
              uint3 thread: SV_DispatchThreadID)
{
    int pixel = int(thread.x);
    if (pixel < Length(sums))
        sums[pixel] = SumChannels(texture.Load(FindPixel(pixel, int(texture.width))));
}

[shader("compute")]
[numthreads(64, 1, 1)]
void StoreGrid(uniform Texture2DView texture, uniform int texel_count, uint3 thread: SV_DispatchThreadID)
{
    int pixel = int(thread.x);
    if (pixel < texel_count)
        texture.Store(FindPixel(pixel, int(texture.width)), float4(0.25f, 0.5f, 0.75f, 1.0f));
}

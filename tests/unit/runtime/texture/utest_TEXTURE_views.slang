// SPDX-License-Identifier: BSD-3-Clause

#include "chrono_compute/runtime/types/ArrayView.h"
#include "chrono_compute/runtime/texture/TextureSampling.slang"

void WriteTexel(ArrayView<float, 2> texels, int index, float4 texel)
{
    [ForceUnroll]
    for (int channel = 0; channel < 4; ++channel)
        texels[index, channel] = texel[channel];
}

[shader("compute")]
[numthreads(64, 1, 1)]
void LoadEveryTexel(uniform Texture2DView texture,
                    uniform int level,
                    uniform ArrayView<float, 2> texels,
                    uint3 thread: SV_DispatchThreadID)
{
    int index = int(thread.x);
    int width = int(texture.MeasureLevel(level).x);
    if (index < texels.shape[0])
        WriteTexel(texels, index, texture.Load(int2(index % width, index / width), level));
}

[shader("compute")]
[numthreads(64, 1, 1)]
void SampleEachTexture(uniform ArrayView<Texture2DView, 1> textures,
                       uniform float u,
                       uniform float v,
                       uniform ArrayView<float, 2> texels,
                       uint3 thread: SV_DispatchThreadID)
{
    int index = int(thread.x);
    if (index < textures.shape[0])
        WriteTexel(texels, index, textures[index].Sample(float2(u, v)));
}

int3 ReadStoredTexel(ArrayView<float, 2> writes, int index)
{
    return int3(float3(writes[index, 0], writes[index, 1], writes[index, 2]));
}

float4 ReadStoredValue(ArrayView<float, 2> writes, int index)
{
    return float4(writes[index, 3], writes[index, 4], writes[index, 5], writes[index, 6]);
}

[shader("compute")]
[numthreads(64, 1, 1)]
void StoreLine(uniform Texture1DView texture,
               uniform ArrayView<float, 2> writes,
               uniform int level,
               uint3 thread: SV_DispatchThreadID)
{
    int index = int(thread.x);
    if (index < writes.shape[0])
        texture.Store(ReadStoredTexel(writes, index).x, ReadStoredValue(writes, index), level);
}

[shader("compute")]
[numthreads(64, 1, 1)]
void StoreImage(uniform Texture2DView texture,
                uniform ArrayView<float, 2> writes,
                uniform int level,
                uint3 thread: SV_DispatchThreadID)
{
    int index = int(thread.x);
    if (index < writes.shape[0])
        texture.Store(ReadStoredTexel(writes, index).xy, ReadStoredValue(writes, index), level);
}

[shader("compute")]
[numthreads(64, 1, 1)]
void StoreVolume(uniform Texture3DView texture,
                 uniform ArrayView<float, 2> writes,
                 uniform int level,
                 uint3 thread: SV_DispatchThreadID)
{
    int index = int(thread.x);
    if (index < writes.shape[0])
        texture.Store(ReadStoredTexel(writes, index), ReadStoredValue(writes, index), level);
}

[shader("compute")]
[numthreads(64, 1, 1)]
void StoreCubeFace(uniform TextureCubeView texture,
                   uniform ArrayView<float, 2> writes,
                   uniform int level,
                   uint3 thread: SV_DispatchThreadID)
{
    int index = int(thread.x);
    if (index < writes.shape[0])
        texture.Store(ReadStoredTexel(writes, index), ReadStoredValue(writes, index), level);
}

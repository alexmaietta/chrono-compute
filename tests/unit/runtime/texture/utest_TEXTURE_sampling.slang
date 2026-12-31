// SPDX-License-Identifier: BSD-3-Clause

#include "chrono_compute/runtime/types/ArrayView.h"
#include "chrono_compute/runtime/texture/TextureSampling.slang"

void StoreTexel(ArrayView<float, 2> texels, int index, float4 texel)
{
    [ForceUnroll]
    for (int channel = 0; channel < 4; ++channel)
        texels[index, channel] = texel[channel];
}

[shader("compute")]
[numthreads(64, 1, 1)]
void SampleLine(uniform Texture1DView texture,
                uniform ArrayView<float, 2> coords,
                uniform float lod,
                uniform ArrayView<float, 2> texels,
                uint3 thread: SV_DispatchThreadID)
{
    int index = int(thread.x);
    if (index < coords.shape[0])
        StoreTexel(texels, index, texture.Sample(coords[index, 0], lod));
}

[shader("compute")]
[numthreads(64, 1, 1)]
void SampleImage(uniform Texture2DView texture,
                 uniform ArrayView<float, 2> coords,
                 uniform float lod,
                 uniform ArrayView<float, 2> texels,
                 uint3 thread: SV_DispatchThreadID)
{
    int index = int(thread.x);
    if (index < coords.shape[0])
        StoreTexel(texels, index, texture.Sample(float2(coords[index, 0], coords[index, 1]), lod));
}

[shader("compute")]
[numthreads(64, 1, 1)]
void SampleVolume(uniform Texture3DView<Float32Texels> texture,
                  uniform ArrayView<float, 2> coords,
                  uniform float lod,
                  uniform ArrayView<float, 2> texels,
                  uint3 thread: SV_DispatchThreadID)
{
    int index = int(thread.x);
    if (index < coords.shape[0])
    {
        float3 uvw = float3(coords[index, 0], coords[index, 1], coords[index, 2]);
        StoreTexel(texels, index, texture.Sample(uvw, lod));
    }
}

[shader("compute")]
[numthreads(64, 1, 1)]
void SampleCube(uniform TextureCubeView texture,
                uniform ArrayView<float, 2> coords,
                uniform float lod,
                uniform ArrayView<float, 2> texels,
                uint3 thread: SV_DispatchThreadID)
{
    int index = int(thread.x);
    if (index < coords.shape[0])
    {
        float3 direction = float3(coords[index, 0], coords[index, 1], coords[index, 2]);
        StoreTexel(texels, index, texture.Sample(direction, lod));
    }
}

[shader("compute")]
[numthreads(64, 1, 1)]
void LoadImage(uniform Texture2DView texture,
               uniform ArrayView<int, 2> positions,
               uniform int level,
               uniform ArrayView<float, 2> texels,
               uint3 thread: SV_DispatchThreadID)
{
    int index = int(thread.x);
    if (index < positions.shape[0])
        StoreTexel(texels, index, texture.Load(int2(positions[index, 0], positions[index, 1]), level));
}

[shader("compute")]
[numthreads(64, 1, 1)]
void LoadLine(uniform Texture1DView texture,
              uniform ArrayView<float, 2> texels,
              uint3 thread: SV_DispatchThreadID)
{
    int index = int(thread.x);
    if (index < texels.shape[0])
        StoreTexel(texels, index, texture.Load(index));
}

[shader("compute")]
[numthreads(64, 1, 1)]
void SampleImageExactly(uniform Texture2DView texture,
                        uniform ArrayView<float, 2> coords,
                        uniform float lod,
                        uniform ArrayView<float, 2> texels,
                        uint3 thread: SV_DispatchThreadID)
{
    int index = int(thread.x);
    if (index < coords.shape[0])
        StoreTexel(texels, index, texture.SampleExact(float2(coords[index, 0], coords[index, 1]), lod));
}

[shader("compute")]
[numthreads(64, 1, 1)]
void SampleVolumeExactly(uniform Texture3DView<Float32Texels> texture,
                         uniform ArrayView<float, 2> coords,
                         uniform float lod,
                         uniform ArrayView<float, 2> texels,
                         uint3 thread: SV_DispatchThreadID)
{
    int index = int(thread.x);
    if (index < coords.shape[0])
        StoreTexel(texels, index, texture.SampleExact(float3(coords[index, 0], coords[index, 1], coords[index, 2]), lod));
}

[shader("compute")]
[numthreads(64, 1, 1)]
void SampleImageFootprint(uniform Texture2DView texture,
                          uniform ArrayView<float, 2> footprints,
                          uniform ArrayView<float, 2> texels,
                          uint3 thread: SV_DispatchThreadID)
{
    int index = int(thread.x);
    if (index >= footprints.shape[0])
        return;
    float2 uv = float2(footprints[index, 0], footprints[index, 1]);
    float2 across = float2(footprints[index, 2], footprints[index, 3]);
    float2 down = float2(footprints[index, 4], footprints[index, 5]);
    StoreTexel(texels, index, texture.SampleFootprint(uv, across, down));
}

[shader("compute")]
[numthreads(64, 1, 1)]
void SampleLineFootprint(uniform Texture1DView<Float32Texels> texture,
                         uniform ArrayView<float, 2> footprints,
                         uniform ArrayView<float, 2> texels,
                         uint3 thread: SV_DispatchThreadID)
{
    int index = int(thread.x);
    if (index >= footprints.shape[0])
        return;
    float position = footprints[index, 0];
    float across = footprints[index, 1];
    float down = footprints[index, 2];
    StoreTexel(texels, index, texture.SampleFootprint(position, across, down));
}

[shader("compute")]
[numthreads(64, 1, 1)]
void SampleVolumeFootprint(uniform Texture3DView<Float32Texels> texture,
                           uniform ArrayView<float, 2> footprints,
                           uniform ArrayView<float, 2> texels,
                           uint3 thread: SV_DispatchThreadID)
{
    int index = int(thread.x);
    if (index >= footprints.shape[0])
        return;
    float3 position = float3(footprints[index, 0], footprints[index, 1], footprints[index, 2]);
    float3 across = float3(footprints[index, 3], footprints[index, 4], footprints[index, 5]);
    float3 down = float3(footprints[index, 6], footprints[index, 7], footprints[index, 8]);
    StoreTexel(texels, index, texture.SampleFootprint(position, across, down));
}

[shader("compute")]
[numthreads(64, 1, 1)]
void SampleCubeFootprint(uniform TextureCubeView texture,
                         uniform ArrayView<float, 2> footprints,
                         uniform ArrayView<float, 2> texels,
                         uint3 thread: SV_DispatchThreadID)
{
    int index = int(thread.x);
    if (index >= footprints.shape[0])
        return;
    float3 position = float3(footprints[index, 0], footprints[index, 1], footprints[index, 2]);
    float3 across = float3(footprints[index, 3], footprints[index, 4], footprints[index, 5]);
    float3 down = float3(footprints[index, 6], footprints[index, 7], footprints[index, 8]);
    StoreTexel(texels, index, texture.SampleFootprint(position, across, down));
}

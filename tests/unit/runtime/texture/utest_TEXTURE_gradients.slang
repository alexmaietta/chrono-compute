// SPDX-License-Identifier: BSD-3-Clause

#include "Decal.h"
#include "chrono_compute/runtime/array/GradArrayView.h"
#include "chrono_compute/runtime/types/ArrayView.h"
#include "chrono_compute/runtime/types/TextureView.h"

static const float4 channel_weights = float4(1.0f, -2.0f, 0.5f, 0.25f);

[Differentiable]
float WeighLine(no_diff Texture1DView<Float32Texels> texture, float u, float lod)
{
    return dot(texture.SampleExact(u, lod), channel_weights);
}

[Differentiable]
float WeighImage(no_diff Texture2DView<Float32Texels> texture, float2 uv, float lod)
{
    return dot(texture.SampleExact(uv, lod), channel_weights);
}

[Differentiable]
float WeighFilteredImage(no_diff Texture2DView<Float32Texels> texture, float2 uv, float lod)
{
    return dot(texture.Sample(uv, lod), channel_weights);
}

[Differentiable]
float WeighVolume(no_diff Texture3DView<Float32Texels> texture, float3 uvw, float lod)
{
    return dot(texture.SampleExact(uvw, lod), channel_weights);
}

[shader("compute")]
[numthreads(64, 1, 1)]
void DifferentiateLine(uniform Texture1DView<Float32Texels> texture,
                       uniform ArrayView<float, 2> queries,
                       uniform ArrayView<float, 2> results,
                       uint3 thread: SV_DispatchThreadID)
{
    int index = int(thread.x);
    if (index >= queries.shape[0])
        return;

    var u = diffPair(queries[index, 0]);
    var lod = diffPair(queries[index, 1]);
    bwd_diff(WeighLine)(texture, u, lod, 1.0f);
    results[index, 0] = u.d;
    results[index, 1] = lod.d;
    results[index, 2] = WeighLine(texture, u.p, lod.p);
}

[shader("compute")]
[numthreads(64, 1, 1)]
void DifferentiateImage(uniform Texture2DView<Float32Texels> texture,
                        uniform ArrayView<float, 2> queries,
                        uniform ArrayView<float, 2> results,
                        uint3 thread: SV_DispatchThreadID)
{
    int index = int(thread.x);
    if (index >= queries.shape[0])
        return;

    var uv = diffPair(float2(queries[index, 0], queries[index, 1]));
    var lod = diffPair(queries[index, 2]);
    bwd_diff(WeighImage)(texture, uv, lod, 1.0f);
    results[index, 0] = uv.d.x;
    results[index, 1] = uv.d.y;
    results[index, 2] = lod.d;
    results[index, 3] = WeighImage(texture, uv.p, lod.p);
}

[shader("compute")]
[numthreads(64, 1, 1)]
void DifferentiateFilteredImage(uniform Texture2DView<Float32Texels> texture,
                                uniform ArrayView<float, 2> queries,
                                uniform ArrayView<float, 2> results,
                                uint3 thread: SV_DispatchThreadID)
{
    int index = int(thread.x);
    if (index >= queries.shape[0])
        return;

    var uv = diffPair(float2(queries[index, 0], queries[index, 1]));
    var lod = diffPair(queries[index, 2]);
    bwd_diff(WeighFilteredImage)(texture, uv, lod, 1.0f);
    results[index, 0] = uv.d.x;
    results[index, 1] = uv.d.y;
    results[index, 2] = lod.d;
    results[index, 3] = WeighFilteredImage(texture, uv.p, lod.p);
}

[shader("compute")]
[numthreads(64, 1, 1)]
void DifferentiateVolume(uniform Texture3DView<Float32Texels> texture,
                         uniform ArrayView<float, 2> queries,
                         uniform ArrayView<float, 2> results,
                         uint3 thread: SV_DispatchThreadID)
{
    int index = int(thread.x);
    if (index >= queries.shape[0])
        return;

    var uvw = diffPair(float3(queries[index, 0], queries[index, 1], queries[index, 2]));
    var lod = diffPair(queries[index, 3]);
    bwd_diff(WeighVolume)(texture, uvw, lod, 1.0f);
    results[index, 0] = uvw.d.x;
    results[index, 1] = uvw.d.y;
    results[index, 2] = uvw.d.z;
    results[index, 3] = lod.d;
    results[index, 4] = WeighVolume(texture, uvw.p, lod.p);
}

[Differentiable]
[shader("compute")]
[numthreads(1, 1, 1)]
void ShadeDecals(uniform texture_gradient_test::Decal base,
                 uniform ArrayView<texture_gradient_test::Decal> layers,
                 uniform GradArrayView<float> shades,
                 uint3 thread: SV_DispatchThreadID)
{
    int layer = int(thread.x);
    if (layer >= Length(layers))
        return;

    float ground = base.gain * base.image.Load(int2(0)).x;
    shades[layer] = ground * layers[layer].gain * layers[layer].image.Load(int2(0)).x;
}

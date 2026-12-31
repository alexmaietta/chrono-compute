// SPDX-License-Identifier: BSD-3-Clause

#include "chrono_compute/runtime/texture/TextureHandles.slang"
#include "chrono_compute/runtime/types/Vector.h"

using namespace chrono_compute;

float4 PlaceOverEverything(uint vertex)
{
    float2 corner = float2((vertex << 1) & 2, vertex & 2);
    return float4(2.0 * corner - 1.0, 0.0, 1.0);
}

[shader("vertex")]
float4 PlaceColor(uint vertex : SV_VertexID, uniform Vec4 color) : SV_Position
{
    return PlaceOverEverything(vertex);
}

[shader("fragment")]
float4 ShadeColor(uniform Vec4 color) : SV_Target
{
    return color;
}

[shader("vertex")]
float4 PlaceImage(uint vertex : SV_VertexID, uniform uint64_t image) : SV_Position
{
    return PlaceOverEverything(vertex);
}

[shader("fragment")]
float4 ShadeImage(uniform uint64_t image) : SV_Target
{
    return FindResource<Sampler2D<float4>>(image).SampleLevel(float2(0.5), 0.0);
}

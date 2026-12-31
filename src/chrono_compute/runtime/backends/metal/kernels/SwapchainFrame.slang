// SPDX-License-Identifier: BSD-3-Clause

#include "chrono_compute/runtime/texture/TextureHandles.slang"

using namespace chrono_compute;

struct FramePixel {
    float4 position: SV_Position;
    float2 uv: TEXCOORD0;
};

[shader("vertex")]
FramePixel PlaceFrame(uniform uint64_t frame, uint corner: SV_VertexID)
{
    float2 place = float2(float((corner << 1) & 2), float(corner & 2));
    FramePixel pixel;
    pixel.position = float4(2.0f * place - 1.0f, 0.0f, 1.0f);
    pixel.uv = float2(place.x, 1.0f - place.y);
    return pixel;
}

[shader("fragment")]
float4 ShadeFrame(uniform uint64_t frame, FramePixel pixel) : SV_Target
{
    return SampleImage<float4>(frame, pixel.uv, 0.0f);
}

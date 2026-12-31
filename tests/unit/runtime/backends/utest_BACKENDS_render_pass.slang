// SPDX-License-Identifier: BSD-3-Clause

#include "chrono_compute/runtime/types/ArrayView.h"
#include "chrono_compute/runtime/types/Vector.h"

struct Corner
{
    float4 position : SV_Position;
    float4 color : COLOR;
};

[shader("vertex")]
Corner PlaceCorner(uint vertex : SV_VertexID,
                   uniform ArrayView<Vec2> corners,
                   uniform ArrayView<int32_t> indices,
                   uniform Vec4 color)
{
    return {float4(corners[indices[int(vertex)]], 0.0, 1.0), color};
}

[shader("fragment")]
float4 FillColor(Corner corner,
                 uniform ArrayView<Vec2> corners,
                 uniform ArrayView<int32_t> indices,
                 uniform Vec4 color) : SV_Target
{
    return corner.color;
}

[shader("compute")]
[numthreads(1, 1, 1)]
void MoveCorners(uint3 thread : SV_DispatchThreadID,
                 uniform ArrayView<Vec2> corners,
                 uniform Vec2 offset)
{
    corners[int(thread.x)] = corners[int(thread.x)] + offset;
}

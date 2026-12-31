// SPDX-License-Identifier: BSD-3-Clause

#include <cstdint>
#include <vector>

#include <gtest/gtest.h>

#include "chrono_compute/autodiff/GradCheck.h"
#include "chrono_compute/runtime/array/Array.h"
#include "chrono_compute/runtime/device/Stream.h"
#include "chrono_compute/runtime/module/Launch.h"
#include "chrono_compute/runtime/module/Module.h"
#include "chrono_compute/spatial/heightfield/Heightfield.h"
#include "support/DeviceTest.h"

using namespace chrono_compute;

namespace {

using HEIGHTFIELD_gradients = DeviceTest;

constexpr const char* source = R"slang(
#include "chrono_compute/spatial/heightfield/Heightfield.slang"

static const int grid = 1;
static const float reach = 100.0f;

[Differentiable]
[shader("compute")]
[numthreads(1, 1, 1)]
void EvaluateHeights(uniform uint64_t heightfield,
                     uniform GradArrayView<Vec3> points,
                     uniform GradArrayView<Vec3> outputs)
{
    static const int face = 3;
    float inside = HeightfieldEvalHeight(heightfield, grid, points[0].xy);
    float beyond_the_edge = HeightfieldEvalHeight(heightfield, grid, points[1].xy);
    outputs[0] = Vec3(inside, beyond_the_edge, 0.0f);
    outputs[1] = HeightfieldGetPoint(heightfield, grid, 1, 2);
    outputs[2] = HeightfieldEvalPosition(heightfield, grid, face, points[0].x, points[0].y);
    outputs[3] = HeightfieldEvalFaceNormal(heightfield, grid, face);
}

[Differentiable]
[shader("compute")]
[numthreads(1, 1, 1)]
void ProjectPoints(uniform uint64_t heightfield,
                   uniform GradArrayView<Vec3> points,
                   uniform GradArrayView<Vec3> outputs)
{
    [MaxIters(2)]
    for (int i = 0; i < 2; ++i)
    {
        MeshQueryPoint found = HeightfieldQueryPoint(heightfield, grid, points[i], reach);
        outputs[i] = HeightfieldEvalPosition(heightfield, grid, found.face, found.u, found.v);
    }
}

[Differentiable]
[shader("compute")]
[numthreads(1, 1, 1)]
void CastRay(uniform uint64_t heightfield,
             uniform GradArrayView<Vec3> ray,
             uniform GradArrayView<Vec3> outputs)
{
    static const float short_reach = 1.0e-3f;
    MeshQueryRay hit = HeightfieldQueryRay(heightfield, grid, ray[0], ray[1], reach);
    MeshQueryRay miss = HeightfieldQueryRay(heightfield, grid, ray[0], ray[1], short_reach);
    outputs[0] = Vec3(hit.t, hit.u, hit.v);
    outputs[1] = hit.normal;
    outputs[2] = Vec3(miss.t, miss.u, miss.v);
}
)slang";

constexpr int32_t border = 1;
constexpr int32_t grid_count = 2;
constexpr int32_t row_count = 5;
constexpr int32_t column_count = 6;

AnyArray TrackHeights(const Stream& stream)
{
    constexpr int32_t distinct_height_count = 7;
    std::vector<float> heights;
    for (int32_t post = 0; post < grid_count * row_count * column_count; ++post)
        heights.push_back(0.08f * static_cast<float>(post * post % distinct_height_count));
    return AnyArray(Array<float>(heights, stream))
        .Reshape({grid_count, row_count, column_count})
        .WithGrad(stream);
}

void CheckKernel(
    const char* kernel,
    const std::vector<Vec3>& queries,
    int32_t output_count,
    const Stream& stream
)
{
    static const Module module(source);
    const auto run = [&](const std::vector<AnyArray>& inputs) {
        const Vec2 spacing = {0.5f, 0.4f};
        const Array<float, 3> heights(inputs[0]);
        const Heightfield heightfield(heights, spacing, stream, {border});
        const AnyArray outputs = Zeros<Vec3>({output_count}, stream).WithGrad(stream);
        Launch(module.GetKernel(kernel), {1, 1, 1}, {heightfield, inputs[1], outputs}, stream);
        return std::vector<AnyArray>{outputs};
    };
    const AnyArray points = Array<Vec3>(queries, stream).WithGrad(stream);
    autodiff::GradCheck(run, {TrackHeights(stream), points}, stream);
}

}  // namespace

TEST_F(HEIGHTFIELD_gradients, follow_heights_points_and_normals)
{
    CheckKernel("EvaluateHeights", {{0.12f, 0.17f, 0.0f}, {5.0f, 0.1f, 0.0f}}, 4, GetStream());
}

TEST_F(HEIGHTFIELD_gradients, follow_the_closest_point)
{
    CheckKernel("ProjectPoints", {{0.12f, 0.17f, 0.9f}, {2.0f, 0.15f, 0.2f}}, 2, GetStream());
}

TEST_F(HEIGHTFIELD_gradients, follow_hits_and_are_zero_for_misses)
{
    CheckKernel("CastRay", {{0.2f, 0.1f, 2.0f}, {-0.1f, 0.05f, -1.0f}}, 3, GetStream());
}

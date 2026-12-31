// SPDX-License-Identifier: BSD-3-Clause

#include "Survey.h"
#include "chrono_compute/runtime/array/AppendArrayView.h"
#include "chrono_compute/runtime/array/GradArrayView.h"
#include "chrono_compute/spatial/mesh/Mesh.slang"

[Differentiable]
[shader("compute")]
[numthreads(64, 1, 1)]
void AddScaledSquares(uniform GradArrayView<float> values,
                      uniform ArrayView<float> weights,
                      uniform float scale,
                      uniform GradArrayView<float> total,
                      uint3 thread: SV_DispatchThreadID)
{
    int i = int(thread.x);
    if (i < Length(values))
        AtomicAdd(total, 0, scale * weights[i] * values[i] * values[i]);
}

interface ICurve
{
    [Differentiable]
    static float Bend(float value);
}

struct Parabola : ICurve
{
    [Differentiable]
    static float Bend(float value)
    {
        return value * value;
    }
}

struct Wave : ICurve
{
    [Differentiable]
    static float Bend(float value)
    {
        return sin(value);
    }
}

[Differentiable]
[shader("compute")]
[numthreads(64, 1, 1)]
void AddBent<Inner : ICurve, Outer : ICurve>(uniform GradArrayView<float> values,
                                             uniform GradArrayView<float> total,
                                             uint3 thread: SV_DispatchThreadID)
{
    int i = int(thread.x);
    if (i < Length(values))
        AtomicAdd(total, 0, Outer.Bend(Inner.Bend(values[i])));
}

[Differentiable]
[shader("compute")]
[numthreads(1, 1, 1)]
void MeasureDistance(uniform uint64_t mesh, uniform Vec3 point, uniform GradArrayView<float> distance)
{
    static const float reach = 100.0f;
    MeshQueryPoint found = MeshQueryPointNoSign(mesh, point, reach);
    distance[0] = length(MeshEvalPosition(mesh, found.face, found.u, found.v) - point);
}

uint64_t ReadAddress(DevicePointer<MeshData> mesh)
{
    return uint64_t(mesh);
}

[Differentiable]
[shader("compute")]
[numthreads(1, 1, 1)]
void MeasureDistanceToMesh(uniform DevicePointer<MeshData> mesh,
                           uniform Vec3 point,
                           uniform GradArrayView<float> distance)
{
    static const float reach = 100.0f;
    uint64_t id = no_diff ReadAddress(mesh);
    MeshQueryPoint found = MeshQueryPointNoSign(id, point, reach);
    distance[0] = length(MeshEvalPosition(id, found.face, found.u, found.v) - point);
}

[Differentiable]
[shader("compute")]
[numthreads(64, 1, 1)]
void MeasureSurvey(uniform module_test::Survey survey, uint3 thread: SV_DispatchThreadID)
{
    static const float reach = 100.0f;
    int i = int(thread.x);
    if (i >= Length(survey.points))
        return;

    Vec3 point = survey.points[i];
    MeshQueryPoint found = MeshQueryPointNoSign(survey.mesh, point, reach);
    survey.distances[i] = length(MeshEvalPosition(survey.mesh, found.face, found.u, found.v) - point);
}

[shader("compute")]
[numthreads(1, 1, 1)]
void Double(uniform DevicePointer<float> value)
{
    *value *= 2.0f;
}

[Differentiable]
[shader("compute")]
[numthreads(64, 1, 1)]
void Weigh(uniform GradArrayView<float> values,
           uniform GradArrayView<float> gain,
           uniform GradArrayView<float> total,
           uint3 thread: SV_DispatchThreadID)
{
    int i = int(thread.x);
    if (i < Length(values))
        AtomicAdd(total, 0, gain[0] * values[i]);
}

[shader("compute")]
[numthreads(64, 1, 1)]
void KeepPositive(uniform ArrayView<double> values,
                  uniform AppendArrayView<int> kept,
                  uniform ArrayView<double> sum,
                  uint3 thread: SV_DispatchThreadID)
{
    int i = int(thread.x);
    if (i >= Length(values) || values[i] <= 0.0)
        return;

    Append(kept, i);
    AtomicAdd(sum, 0, values[i]);
}

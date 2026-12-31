// SPDX-License-Identifier: BSD-3-Clause

#include <cstdint>
#include <vector>

#include <benchmark/benchmark.h>

#include "chrono_compute/runtime/array/Array.h"
#include "chrono_compute/runtime/module/Launch.h"
#include "chrono_compute/runtime/module/Module.h"
#include "chrono_compute/runtime/texture/Texture.h"
#include "chrono_compute/spatial/mesh/Mesh.h"
#include "support/BenchmarkGeometry.h"
#include "support/DeviceBenchmark.h"
#include "support/TapeBenchmark.h"

using namespace chrono_compute;

namespace {

constexpr int32_t query_count = 1 << 18;
constexpr uint32_t query_seed = 79;
constexpr float query_extent = 1.5f;

constexpr const char* mesh_source = R"slang(
#include "chrono_compute/spatial/mesh/Mesh.slang"

static const float reach = 100.0f;

[Differentiable]
[shader("compute")]
[CudaMaxRegisters(64)]
[numthreads(64, 1, 1)]
void ProjectPoints(uniform uint64_t mesh,
                   uniform GradArrayView<Vec3> points,
                   uniform GradArrayView<Vec3> results,
                   uint3 thread: SV_DispatchThreadID)
{
    int i = int(thread.x);
    if (i >= Length(points))
        return;

    MeshQueryPoint found = MeshQueryPointNoSign(mesh, points[i], reach);
    results[i] = MeshEvalPosition(mesh, found.face, found.u, found.v);
}

[Differentiable]
[shader("compute")]
[CudaMaxRegisters(64)]
[numthreads(64, 1, 1)]
void CastRays(uniform uint64_t mesh,
              uniform GradArrayView<Vec3> points,
              uniform GradArrayView<Vec3> results,
              uint3 thread: SV_DispatchThreadID)
{
    int i = int(thread.x);
    if (i >= Length(points))
        return;

    Vec3 origin = 2.0f * points[i];
    MeshQueryRay hit = MeshQueryRay(mesh, origin, -origin, reach);
    results[i] = hit.t * hit.normal;
}
)slang";

constexpr const char* texture_source = R"slang(
#include "chrono_compute/runtime/array/GradArrayView.h"
#include "chrono_compute/runtime/texture/TextureSampling.slang"

[Differentiable]
[shader("compute")]
[numthreads(64, 1, 1)]
void SampleImage(uniform Texture2DView<Float32Texels> texture,
                 uniform GradArrayView<Vec3> points,
                 uniform GradArrayView<float> results,
                 uint3 thread: SV_DispatchThreadID)
{
    int i = int(thread.x);
    if (i < Length(points))
        results[i] = texture.SampleExact(points[i].xy, 0.0f).x;
}
)slang";

Kernel GetMeshKernel(const char* name)
{
    static const Module module(mesh_source);
    return module.GetKernel(name);
}

Kernel GetTextureKernel()
{
    static const Module module(texture_source);
    return module.GetKernel("SampleImage");
}

template <typename T>
AnyArray TrackZeros(const Stream& stream)
{
    return Zeros<T, 1>({query_count}, stream).WithGrad(stream);
}

AnyArray TrackPoints(const Stream& stream)
{
    return Array<Vec3>(MakeRandomPoints(query_count, query_extent, query_seed), stream)
        .WithGrad(stream);
}

struct MeshQueries {
    explicit MeshQueries(int32_t rows)
        : surface(MakeBumpySphere(rows, BenchmarkDevice::GetStream())),
          mesh(
              surface.points.WithGrad(BenchmarkDevice::GetStream()),
              surface.indices,
              BenchmarkDevice::GetStream()
          ),
          points(TrackPoints(BenchmarkDevice::GetStream())),
          results(TrackZeros<Vec3>(BenchmarkDevice::GetStream()))
    {
    }

    void Run(const char* kernel) const
    {
        Launch(
            GetMeshKernel(kernel),
            {query_count, 1, 1},
            {mesh, points, results},
            BenchmarkDevice::GetStream()
        );
    }

    SurfaceMesh surface;
    Mesh mesh;
    AnyArray points;
    AnyArray results;
};

void RunMeshQueries(benchmark::State& state, const char* kernel)
{
    const MeshQueries queries(static_cast<int32_t>(state.range(0)));
    TimeWork(state, query_count, [&] { queries.Run(kernel); });
}

void PlayMeshQueriesBackward(benchmark::State& state, const char* kernel)
{
    const MeshQueries queries(static_cast<int32_t>(state.range(0)));
    TimeBackward(state, query_count, queries.results, [&] { queries.Run(kernel); });
}

Texture2D MakeImage(int32_t width)
{
    const Stream stream = BenchmarkDevice::GetStream();
    TextureSampling sampling;
    sampling.address_modes.fill(TextureAddressMode::Wrap);
    return Texture2D(
        AnyArray(Zeros<float, 2>({width, width}, stream)).WithGrad(stream), stream, {}, sampling
    );
}

void SampleImages(const Texture2D& image, const AnyArray& points, const AnyArray& results)
{
    Launch(
        GetTextureKernel(),
        {query_count, 1, 1},
        {image, points, results},
        BenchmarkDevice::GetStream()
    );
}

void RunImageSamples(benchmark::State& state)
{
    const Texture2D image = MakeImage(static_cast<int32_t>(state.range(0)));
    const AnyArray points = TrackPoints(BenchmarkDevice::GetStream());
    const AnyArray results = TrackZeros<float>(BenchmarkDevice::GetStream());
    TimeWork(state, query_count, [&] { SampleImages(image, points, results); });
}

void PlayImageSamplesBackward(benchmark::State& state)
{
    const Texture2D image = MakeImage(static_cast<int32_t>(state.range(0)));
    const AnyArray points = TrackPoints(BenchmarkDevice::GetStream());
    const AnyArray results = TrackZeros<float>(BenchmarkDevice::GetStream());
    TimeBackward(state, query_count, results, [&] { SampleImages(image, points, results); });
}

constexpr auto mesh_rows = ApplySizes<64, 512>;
constexpr auto image_widths = ApplySizes<16, 1024>;

}  // namespace

BENCHMARK_CAPTURE(RunMeshQueries, closest, "ProjectPoints")->Apply(mesh_rows);
BENCHMARK_CAPTURE(PlayMeshQueriesBackward, closest, "ProjectPoints")->Apply(mesh_rows);
BENCHMARK_CAPTURE(RunMeshQueries, rays, "CastRays")->Apply(mesh_rows);
BENCHMARK_CAPTURE(PlayMeshQueriesBackward, rays, "CastRays")->Apply(mesh_rows);
BENCHMARK(RunImageSamples)->Apply(image_widths);
BENCHMARK(PlayImageSamplesBackward)->Apply(image_widths);

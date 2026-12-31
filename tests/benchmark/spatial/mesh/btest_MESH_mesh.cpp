// SPDX-License-Identifier: BSD-3-Clause

#include <array>
#include <cstdint>

#include <benchmark/benchmark.h>

#include "btest_MESH_mesh_kernels.h"
#include "chrono_compute/runtime/array/Array.h"
#include "chrono_compute/runtime/device/TypedKernel.h"
#include "chrono_compute/spatial/mesh/Mesh.h"
#include "support/BenchmarkGeometry.h"
#include "support/DeviceBenchmark.h"

using namespace chrono_compute;

namespace {

constexpr int32_t image_width = 1024;
constexpr int32_t probe_count = 1 << 18;
constexpr uint32_t probe_seed = 79;
constexpr float probe_extent = 1.5f;

MeshOptions DescribeSahMesh()
{
    MeshOptions options;
    options.bvh_constructor = BvhConstructor::Sah;
    return options;
}

MeshOptions DescribeWindingMesh()
{
    MeshOptions options;
    options.support_winding_number = true;
    return options;
}

std::array<uint32_t, 3> CoverItems(int64_t count)
{
    return {static_cast<uint32_t>(count), 1, 1};
}

SurfaceMesh MakeSurface(const benchmark::State& state)
{
    return MakeBumpySphere(static_cast<int32_t>(state.range(0)), BenchmarkDevice::GetStream());
}

void BuildMesh(benchmark::State& state, MeshOptions options)
{
    const SurfaceMesh surface = MakeSurface(state);
    const Stream stream = BenchmarkDevice::GetStream();

    TimeWork(state, surface.CountFaces(), [&] {
        Mesh(surface.points, surface.indices, stream, options);
    });
}

void RefitMesh(benchmark::State& state, MeshOptions options)
{
    const SurfaceMesh surface = MakeSurface(state);
    const Stream stream = BenchmarkDevice::GetStream();
    Mesh mesh(surface.points, surface.indices, stream, options);

    TimeWork(state, surface.CountFaces(), [&] { mesh.Refit(stream); });
}

void TraceMesh(benchmark::State& state, MeshOptions options)
{
    constexpr int32_t pixel_count = image_width * image_width;
    const SurfaceMesh surface = MakeSurface(state);
    const Stream stream = BenchmarkDevice::GetStream();
    const Mesh mesh(surface.points, surface.indices, stream, options);
    const Array<float> depths = Empty<float>({pixel_count}, stream.GetDevice());

    TimeWork(state, pixel_count, [&] {
        Launch(
            mesh_benchmark::TraceMesh,
            CoverItems(pixel_count),
            {mesh.GetId(), image_width, depths},
            stream
        );
    });
}

void FindClosestPoints(benchmark::State& state)
{
    const SurfaceMesh surface = MakeSurface(state);
    const Stream stream = BenchmarkDevice::GetStream();
    const Mesh mesh(surface.points, surface.indices, stream);
    const Array<Vec3> probes(MakeRandomPoints(probe_count, probe_extent, probe_seed), stream);
    const Array<int32_t> faces = Empty<int32_t>({probe_count}, stream.GetDevice());

    TimeWork(state, probe_count, [&] {
        Launch(
            mesh_benchmark::FindClosestPoints,
            CoverItems(probe_count),
            {mesh.GetId(), probes, faces},
            stream
        );
    });
}

void FindWindingSigns(benchmark::State& state)
{
    const SurfaceMesh surface = MakeSurface(state);
    const Stream stream = BenchmarkDevice::GetStream();
    const Mesh mesh(surface.points, surface.indices, stream, DescribeWindingMesh());
    const Array<Vec3> probes(MakeRandomPoints(probe_count, probe_extent, probe_seed), stream);
    const Array<float> signs = Empty<float>({probe_count}, stream.GetDevice());

    TimeWork(state, probe_count, [&] {
        Launch(
            mesh_benchmark::FindWindingSigns,
            CoverItems(probe_count),
            {mesh.GetId(), probes, signs},
            stream
        );
    });
}

constexpr auto device_rows = ApplySizes<64, 256, 1024>;
constexpr auto host_rows = ApplySizes<64, 256>;

}  // namespace

BENCHMARK_CAPTURE(BuildMesh, lbvh, MeshOptions{})->Apply(device_rows);
BENCHMARK_CAPTURE(BuildMesh, sah, DescribeSahMesh())->Apply(host_rows);
BENCHMARK_CAPTURE(BuildMesh, winding, DescribeWindingMesh())->Apply(device_rows);
BENCHMARK_CAPTURE(RefitMesh, lbvh, MeshOptions{})->Apply(device_rows);
BENCHMARK_CAPTURE(RefitMesh, winding, DescribeWindingMesh())->Apply(device_rows);
BENCHMARK_CAPTURE(TraceMesh, lbvh, MeshOptions{})->Apply(device_rows);
BENCHMARK_CAPTURE(TraceMesh, sah, DescribeSahMesh())->Apply(host_rows);
BENCHMARK(FindClosestPoints)->Apply(device_rows);
BENCHMARK(FindWindingSigns)->Apply(device_rows);

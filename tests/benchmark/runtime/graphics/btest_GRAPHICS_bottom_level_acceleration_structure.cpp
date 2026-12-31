// SPDX-License-Identifier: BSD-3-Clause

#include <array>
#include <cstdint>
#include <vector>

#include <benchmark/benchmark.h>

#include "btest_GRAPHICS_graphics_kernels.h"
#include "chrono_compute/runtime/array/Array.h"
#include "chrono_compute/runtime/device/TypedKernel.h"
#include "chrono_compute/runtime/graphics/BottomLevelAccelerationStructure.h"
#include "chrono_compute/runtime/graphics/InstanceAccelerationStructure.h"
#include "chrono_compute/runtime/types/Transform.h"
#include "support/BenchmarkGeometry.h"
#include "support/DeviceBenchmark.h"

using namespace chrono_compute;
using namespace chrono_compute::graphics;

namespace {

constexpr int32_t batch_mesh_rows = 16;

std::vector<TriangleGeometry> DescribeGeometry(const SurfaceMesh& surface)
{
    return {TriangleGeometry{surface.points, AnyArray(surface.indices)}};
}

SurfaceMesh MakeSurface(const benchmark::State& state)
{
    return MakeBumpySphere(static_cast<int32_t>(state.range(0)), BenchmarkDevice::GetStream());
}

void RecordMemorySize(benchmark::State& state, const BottomLevelAccelerationStructure& structure)
{
    state.counters["bytes"] = static_cast<double>(structure.GetMemorySize());
}

void BuildBottomLevel(benchmark::State& state, BottomLevelOptions options)
{
    const SurfaceMesh surface = MakeSurface(state);
    const std::vector<TriangleGeometry> geometry = DescribeGeometry(surface);
    const Stream stream = BenchmarkDevice::GetStream();

    TimeWork(state, surface.CountFaces(), [&] {
        BottomLevelAccelerationStructure(geometry, options, stream);
    });
    RecordMemorySize(state, BottomLevelAccelerationStructure(geometry, options, stream));
}

void RebuildBottomLevel(benchmark::State& state, BottomLevelOptions options)
{
    const SurfaceMesh surface = MakeSurface(state);
    const std::vector<TriangleGeometry> geometry = DescribeGeometry(surface);
    const Stream stream = BenchmarkDevice::GetStream();
    const BottomLevelAccelerationStructure structure(geometry, options, stream);

    TimeWork(state, surface.CountFaces(), [&] { structure.Rebuild(geometry, stream); });
}

void RefitBottomLevel(benchmark::State& state, BottomLevelOptions options)
{
    const SurfaceMesh surface = MakeSurface(state);
    const std::vector<TriangleGeometry> geometry = DescribeGeometry(surface);
    const Stream stream = BenchmarkDevice::GetStream();
    const BottomLevelAccelerationStructure structure(geometry, options, stream);

    TimeWork(state, surface.CountFaces(), [&] { structure.Refit(geometry, stream); });
}

void BuildBottomLevelBatch(benchmark::State& state, BottomLevelOptions options)
{
    const int64_t mesh_count = state.range(0);
    const Stream stream = BenchmarkDevice::GetStream();
    const SurfaceMesh surface = MakeBumpySphere(batch_mesh_rows, stream);
    const std::vector<std::vector<TriangleGeometry>> geometry_lists(
        static_cast<size_t>(mesh_count), DescribeGeometry(surface)
    );

    TimeWork(state, mesh_count * surface.CountFaces(), [&] {
        BuildBottomLevels(geometry_lists, options, stream);
    });
}

void RefitBottomLevelBatch(benchmark::State& state, BottomLevelOptions options)
{
    const int64_t mesh_count = state.range(0);
    const Stream stream = BenchmarkDevice::GetStream();
    const SurfaceMesh surface = MakeBumpySphere(batch_mesh_rows, stream);
    const std::vector<std::vector<TriangleGeometry>> geometry_lists(
        static_cast<size_t>(mesh_count), DescribeGeometry(surface)
    );
    const std::vector<BottomLevelAccelerationStructure> structures =
        BuildBottomLevels(geometry_lists, options, stream);

    TimeWork(state, mesh_count * surface.CountFaces(), [&] {
        RefitBottomLevels(structures, geometry_lists, stream);
    });
}

InstanceAccelerationStructure PlaceAtOrigin(const BottomLevelAccelerationStructure& structure)
{
    const Stream stream = BenchmarkDevice::GetStream();
    const Transform identity = {{0.0f, 0.0f, 0.0f}, {0.0f, 0.0f, 0.0f, 1.0f}};
    const InstanceInputs inputs = {
        Array<Transform, 2>(Array<Transform>({identity}, stream).GetBuffer(), {1, 1}),
        Zeros<int32_t, 2>({1, 1}, stream),
        Full<uint8_t, 2>({1, 1}, 0xFF, stream),
    };

    const InstanceAccelerationStructure instances({structure}, {1, 1}, {}, stream);
    instances.Rebuild(inputs, stream);
    return instances;
}

void TraceBottomLevel(benchmark::State& state, BottomLevelOptions options)
{
    constexpr int32_t image_width = 1024;
    constexpr int32_t pixel_count = image_width * image_width;
    const SurfaceMesh surface = MakeSurface(state);
    const Stream stream = BenchmarkDevice::GetStream();
    const BottomLevelAccelerationStructure structure(DescribeGeometry(surface), options, stream);
    const InstanceAccelerationStructure instances = PlaceAtOrigin(structure);
    const Array<float> depths = Empty<float>({pixel_count}, stream.GetDevice());

    TimeWork(state, pixel_count, [&] {
        Launch(
            graphics_benchmark::TraceStructure,
            {pixel_count, 1, 1},
            {instances.GetId(0), image_width, depths},
            stream
        );
    });
}

const BottomLevelOptions fast_trace = {};
const BottomLevelOptions fast_build = {{BuildPreference::FastBuild}};
const BottomLevelOptions compacted = {{}, true};
const BottomLevelOptions updatable_fast_trace = {{BuildPreference::FastTrace, true}};
const BottomLevelOptions updatable_fast_build = {{BuildPreference::FastBuild, true}};

constexpr auto mesh_rows = ApplySizes<64, 256, 1024>;
constexpr auto batch_sizes = ApplySizes<16, 256, 1024>;

}  // namespace

BENCHMARK_CAPTURE(BuildBottomLevel, fast_trace, fast_trace)->Apply(mesh_rows);
BENCHMARK_CAPTURE(BuildBottomLevel, fast_build, fast_build)->Apply(mesh_rows);
BENCHMARK_CAPTURE(BuildBottomLevel, compacted, compacted)->Apply(mesh_rows);
BENCHMARK_CAPTURE(RebuildBottomLevel, fast_trace, fast_trace)->Apply(mesh_rows);
BENCHMARK_CAPTURE(RebuildBottomLevel, fast_build, fast_build)->Apply(mesh_rows);
BENCHMARK_CAPTURE(RefitBottomLevel, fast_trace, updatable_fast_trace)->Apply(mesh_rows);
BENCHMARK_CAPTURE(RefitBottomLevel, fast_build, updatable_fast_build)->Apply(mesh_rows);
BENCHMARK_CAPTURE(BuildBottomLevelBatch, fast_trace, fast_trace)->Apply(batch_sizes);
BENCHMARK_CAPTURE(BuildBottomLevelBatch, compacted, compacted)->Apply(batch_sizes);
BENCHMARK_CAPTURE(RefitBottomLevelBatch, fast_trace, updatable_fast_trace)->Apply(batch_sizes);
BENCHMARK_CAPTURE(TraceBottomLevel, fast_trace, fast_trace)->Apply(mesh_rows);
BENCHMARK_CAPTURE(TraceBottomLevel, fast_build, fast_build)->Apply(mesh_rows);
BENCHMARK_CAPTURE(TraceBottomLevel, compacted, compacted)->Apply(mesh_rows);

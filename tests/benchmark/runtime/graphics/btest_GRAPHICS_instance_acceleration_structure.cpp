// SPDX-License-Identifier: BSD-3-Clause

#include <cstdint>
#include <vector>

#include <benchmark/benchmark.h>

#include "chrono_compute/runtime/array/Array.h"
#include "chrono_compute/runtime/graphics/BottomLevelAccelerationStructure.h"
#include "chrono_compute/runtime/graphics/InstanceAccelerationStructure.h"
#include "chrono_compute/runtime/types/Transform.h"
#include "support/BenchmarkGeometry.h"
#include "support/DeviceBenchmark.h"

using namespace chrono_compute;
using namespace chrono_compute::graphics;

namespace {

constexpr int32_t instances_per_world = 64;

struct WorldScene {
    BottomLevelAccelerationStructure bottom_level;
    InstanceInputs inputs;
    InstanceAccelerationStructure instances;
};

Array<Transform, 2> PlaceOnGrid(int32_t world_count, const Stream& stream)
{
    constexpr float spacing = 3.0f;
    constexpr int32_t row_length = 8;

    std::vector<Transform> poses;
    for (int32_t world = 0; world < world_count; ++world)
    {
        for (int32_t instance = 0; instance < instances_per_world; ++instance)
        {
            const float x = spacing * static_cast<float>(instance % row_length);
            const float y = spacing * static_cast<float>(instance / row_length);
            poses.push_back({{x, y, 0.0f}, {0.0f, 0.0f, 0.0f, 1.0f}});
        }
    }
    return Array<Transform, 2>(
        Array<Transform>(poses, stream).GetBuffer(), {world_count, instances_per_world}
    );
}

WorldScene MakeWorlds(int32_t world_count)
{
    constexpr int32_t mesh_rows = 16;
    const Stream stream = BenchmarkDevice::GetStream();
    const std::array<int32_t, 2> shape = {world_count, instances_per_world};
    const SurfaceMesh surface = MakeBumpySphere(mesh_rows, stream);
    const BottomLevelAccelerationStructure bottom_level(
        {TriangleGeometry{surface.points, AnyArray(surface.indices)}}, {}, stream
    );

    const AccelerationStructureOptions updatable = {BuildPreference::FastTrace, true};
    return {
        bottom_level,
        {PlaceOnGrid(world_count, stream),
         Zeros<int32_t, 2>(shape, stream),
         Full<uint8_t, 2>(shape, 0xFF, stream)},
        InstanceAccelerationStructure({bottom_level}, shape, updatable, stream),
    };
}

void RebuildInstances(benchmark::State& state)
{
    const int32_t world_count = static_cast<int32_t>(state.range(0));
    const WorldScene scene = MakeWorlds(world_count);
    const Stream stream = BenchmarkDevice::GetStream();

    TimeWork(state, int64_t{world_count} * instances_per_world, [&] {
        scene.instances.Rebuild(scene.inputs, stream);
    });
}

void RefitInstances(benchmark::State& state)
{
    const int32_t world_count = static_cast<int32_t>(state.range(0));
    const WorldScene scene = MakeWorlds(world_count);
    const Stream stream = BenchmarkDevice::GetStream();
    scene.instances.Rebuild(scene.inputs, stream);

    TimeWork(state, int64_t{world_count} * instances_per_world, [&] {
        scene.instances.Refit(scene.inputs.poses, stream);
    });
}

constexpr auto world_counts = ApplySizes<16, 256, 4096>;

}  // namespace

BENCHMARK(RebuildInstances)->Apply(world_counts);
BENCHMARK(RefitInstances)->Apply(world_counts);

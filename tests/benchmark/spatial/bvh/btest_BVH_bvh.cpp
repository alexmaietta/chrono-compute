// SPDX-License-Identifier: BSD-3-Clause

#include <array>
#include <cmath>
#include <cstdint>
#include <vector>

#include <benchmark/benchmark.h>

#include "btest_BVH_bvh_kernels.h"
#include "chrono_compute/runtime/array/Array.h"
#include "chrono_compute/runtime/device/TypedKernel.h"
#include "chrono_compute/spatial/bvh/Bvh.h"
#include "support/BenchmarkGeometry.h"
#include "support/DeviceBenchmark.h"

using namespace chrono_compute;

namespace {

constexpr uint32_t box_seed = 1234;
constexpr uint32_t query_seed = 5678;
constexpr int64_t world_count = 1024;

struct Boxes {
    Array<Vec3> lowers;
    Array<Vec3> uppers;
};

float FindCellExtent(int64_t boxes_per_world)
{
    constexpr double boxes_per_cell = 4.0;
    return static_cast<float>(
        0.5 * std::cbrt(static_cast<double>(boxes_per_world) / boxes_per_cell)
    );
}

Boxes MakeBoxes(int64_t count, int64_t boxes_per_world, uint32_t seed)
{
    constexpr float half_size = 0.25f;
    const Stream stream = BenchmarkDevice::GetStream();

    std::vector<Vec3> lowers;
    std::vector<Vec3> uppers;
    for (const Vec3& center : MakeRandomPoints(count, FindCellExtent(boxes_per_world), seed))
    {
        lowers.push_back({center.x - half_size, center.y - half_size, center.z - half_size});
        uppers.push_back({center.x + half_size, center.y + half_size, center.z + half_size});
    }
    return {Array<Vec3>(lowers, stream), Array<Vec3>(uppers, stream)};
}

Array<int32_t> MakeWorldGroups(int64_t count)
{
    const int64_t boxes_per_world = count / world_count;
    std::vector<int32_t> groups;
    for (int64_t box = 0; box < count; ++box)
        groups.push_back(static_cast<int32_t>(box / boxes_per_world));
    return Array<int32_t>(groups, BenchmarkDevice::GetStream());
}

std::array<uint32_t, 3> CoverItems(int64_t count)
{
    return {static_cast<uint32_t>(count), 1, 1};
}

void BuildBvh(benchmark::State& state, BvhConstructor constructor)
{
    const int64_t count = state.range(0);
    const Boxes boxes = MakeBoxes(count, count, box_seed);
    const Stream stream = BenchmarkDevice::GetStream();
    BvhOptions options;
    options.constructor = constructor;

    TimeWork(state, count, [&] { Bvh(boxes.lowers, boxes.uppers, stream, options); });
}

void BuildWorldBvh(benchmark::State& state)
{
    const int64_t count = state.range(0);
    const Boxes boxes = MakeBoxes(count, count / world_count, box_seed);
    const Stream stream = BenchmarkDevice::GetStream();
    BvhOptions options;
    options.groups = MakeWorldGroups(count);

    TimeWork(state, count, [&] { Bvh(boxes.lowers, boxes.uppers, stream, options); });
}

void RebuildBvh(benchmark::State& state)
{
    const int64_t count = state.range(0);
    const Boxes boxes = MakeBoxes(count, count, box_seed);
    const Stream stream = BenchmarkDevice::GetStream();
    Bvh bvh(boxes.lowers, boxes.uppers, stream);

    TimeWork(state, count, [&] { bvh.Rebuild(stream); });
}

void RefitBvh(benchmark::State& state)
{
    const int64_t count = state.range(0);
    const Boxes boxes = MakeBoxes(count, count, box_seed);
    const Stream stream = BenchmarkDevice::GetStream();
    Bvh bvh(boxes.lowers, boxes.uppers, stream);

    TimeWork(state, count, [&] { bvh.Refit(stream); });
}

void FindNearestBoxes(benchmark::State& state)
{
    const int64_t count = state.range(0);
    const Boxes boxes = MakeBoxes(count, count, box_seed);
    const Stream stream = BenchmarkDevice::GetStream();
    const Bvh bvh(boxes.lowers, boxes.uppers, stream);

    std::vector<Vec3> directions = MakeRandomPoints(count, 1.0f, query_seed + 1);
    for (Vec3& direction : directions)
    {
        const float length = std::sqrt(
            direction.x * direction.x + direction.y * direction.y + direction.z * direction.z
        );
        direction = {direction.x / length, direction.y / length, direction.z / length};
    }
    const Array<Vec3> origins(MakeRandomPoints(count, FindCellExtent(count), query_seed), stream);
    const Array<Vec3> device_directions(directions, stream);
    const Array<int32_t> nearest =
        Empty<int32_t>({static_cast<int32_t>(count)}, stream.GetDevice());

    TimeWork(state, count, [&] {
        Launch(
            bvh_benchmark::FindNearestBoxes,
            CoverItems(count),
            {bvh.GetId(), origins, device_directions, nearest},
            stream
        );
    });
}

void CountOverlaps(benchmark::State& state)
{
    const int64_t count = state.range(0);
    const Boxes boxes = MakeBoxes(count, count, box_seed);
    const Boxes queries = MakeBoxes(count, count, query_seed);
    const Stream stream = BenchmarkDevice::GetStream();
    const Bvh bvh(boxes.lowers, boxes.uppers, stream);
    const Array<int32_t> counts = Empty<int32_t>({static_cast<int32_t>(count)}, stream.GetDevice());

    TimeWork(state, count, [&] {
        Launch(
            bvh_benchmark::CountOverlaps,
            CoverItems(count),
            {bvh.GetId(), queries.lowers, queries.uppers, counts},
            stream
        );
    });
}

constexpr auto device_sizes = ApplySizes<1 << 16, 1 << 18, 1 << 20, 1 << 22>;
constexpr auto host_sizes = ApplySizes<1 << 16, 1 << 18>;

}  // namespace

BENCHMARK_CAPTURE(BuildBvh, lbvh, BvhConstructor::Lbvh)->Apply(device_sizes);
BENCHMARK_CAPTURE(BuildBvh, sah, BvhConstructor::Sah)->Apply(host_sizes);
BENCHMARK_CAPTURE(BuildBvh, median, BvhConstructor::Median)->Apply(host_sizes);
BENCHMARK(BuildWorldBvh)->Apply(device_sizes);
BENCHMARK(RebuildBvh)->Apply(device_sizes);
BENCHMARK(RefitBvh)->Apply(device_sizes);
BENCHMARK(FindNearestBoxes)->Apply(device_sizes);
BENCHMARK(CountOverlaps)->Apply(device_sizes);

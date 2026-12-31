// SPDX-License-Identifier: BSD-3-Clause

#include <algorithm>
#include <cstdint>
#include <random>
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

constexpr int32_t world_count = 4096;
constexpr int32_t bodies_per_world = 64;
constexpr int32_t body_count = world_count * bodies_per_world;
constexpr float room_extent = 5.0f;

enum class Motion {
    None,
    DriftOneMeter,
    DriftFiveMeters,
    LeaveTheOrigin,
    SettleIntoAPile,
    SpreadOut,
    OneBodyFliesAway,
};

struct Bodies {
    std::vector<Vec3> built;
    std::vector<Vec3> moved;
};

std::vector<Vec3> Scale(std::vector<Vec3> points, const Vec3& scale)
{
    for (Vec3& point : points)
        point = {point.x * scale.x, point.y * scale.y, point.z * scale.z};
    return points;
}

std::vector<Vec3> Drift(std::vector<Vec3> points, float distance)
{
    std::mt19937 generator(3);
    std::normal_distribution<float> step(0.0f, distance);
    for (Vec3& point : points)
        point = {point.x + step(generator), point.y + step(generator), point.z + step(generator)};
    return points;
}

std::vector<Vec3> SendOneBodyAway(std::vector<Vec3> points)
{
    constexpr float kilometer = 1000.0f;
    for (size_t body = 0; body < points.size(); body += bodies_per_world)
        points[body].x += kilometer;
    return points;
}

Bodies MakeBodies(Motion motion)
{
    const std::vector<Vec3> room = MakeRandomPoints(body_count, room_extent, 1);
    const std::vector<Vec3> other_room = MakeRandomPoints(body_count, room_extent, 2);
    switch (motion)
    {
    case Motion::None:
        return {room, room};
    case Motion::DriftOneMeter:
        return {room, Drift(room, 1.0f)};
    case Motion::DriftFiveMeters:
        return {room, Drift(room, 5.0f)};
    case Motion::LeaveTheOrigin:
        return {std::vector<Vec3>(body_count, {0.0f, 0.0f, 0.0f}), room};
    case Motion::SettleIntoAPile:
        return {room, Scale(other_room, {0.3f, 0.3f, 0.1f})};
    case Motion::SpreadOut:
        return {room, Scale(room, {3.0f, 3.0f, 3.0f})};
    case Motion::OneBodyFliesAway:
        return {room, SendOneBodyAway(room)};
    }
    return {};
}

struct Bounds {
    Array<Vec3> lowers = Empty<Vec3>({body_count}, BenchmarkDevice::Get());
    Array<Vec3> uppers = Empty<Vec3>({body_count}, BenchmarkDevice::Get());

    void Enclose(const std::vector<Vec3>& centers)
    {
        constexpr float half_size = 0.2f;
        const Stream stream = BenchmarkDevice::GetStream();
        std::vector<Vec3> lower_corners;
        std::vector<Vec3> upper_corners;
        for (const Vec3& center : centers)
        {
            lower_corners.push_back(
                {center.x - half_size, center.y - half_size, center.z - half_size}
            );
            upper_corners.push_back(
                {center.x + half_size, center.y + half_size, center.z + half_size}
            );
        }
        lowers.Assign(lower_corners, stream);
        uppers.Assign(upper_corners, stream);
    }
};

Array<int32_t> MakeWorldGroups()
{
    std::vector<int32_t> groups;
    for (int32_t body = 0; body < body_count; ++body)
        groups.push_back(body / bodies_per_world);
    return Array<int32_t>(groups, BenchmarkDevice::GetStream());
}

BvhOptions GroupByWorld()
{
    BvhOptions options;
    options.groups = MakeWorldGroups();
    return options;
}

BvhOptions TrackWorldGrowth()
{
    BvhOptions options = GroupByWorld();
    options.group_count = world_count;
    options.track_growth = true;
    return options;
}

Bvh BuildWorlds(const Bounds& bounds, const BvhOptions& options = TrackWorldGrowth())
{
    return Bvh(bounds.lowers, bounds.uppers, BenchmarkDevice::GetStream(), options);
}

float FindMedianGrowth(const Bvh& bvh)
{
    const Stream stream = BenchmarkDevice::GetStream();
    const Array<float> growth = Empty<float>({world_count}, stream.GetDevice());
    bvh.MeasureGrowth(growth, stream);

    std::vector<float> values = growth.List(stream);
    const auto middle = values.begin() + world_count / 2;
    std::nth_element(values.begin(), middle, values.end());
    return *middle;
}

void TimeWorldOverlaps(benchmark::State& state, const Bvh& bvh)
{
    const Stream stream = BenchmarkDevice::GetStream();
    const Array<int32_t> counts = Empty<int32_t>({body_count}, stream.GetDevice());
    const float growth = FindMedianGrowth(bvh);

    TimeWork(state, body_count, [&] {
        Launch(
            bvh_benchmark::CountWorldOverlaps,
            {static_cast<uint32_t>(body_count), 1, 1},
            {bvh.GetId(), *bvh.GetGroupRoots(), *bvh.GetGroups(), counts},
            stream
        );
    });
    state.counters["growth"] = growth;
}

void QueryRefitted(benchmark::State& state, Motion motion)
{
    const Bodies bodies = MakeBodies(motion);
    Bounds bounds;
    bounds.Enclose(bodies.built);
    Bvh bvh = BuildWorlds(bounds);

    bounds.Enclose(bodies.moved);
    bvh.Refit(BenchmarkDevice::GetStream());
    TimeWorldOverlaps(state, bvh);
}

void QueryRebuilt(benchmark::State& state, Motion motion)
{
    Bounds bounds;
    bounds.Enclose(MakeBodies(motion).moved);
    TimeWorldOverlaps(state, BuildWorlds(bounds));
}

void RefitWorlds(benchmark::State& state)
{
    Bounds bounds;
    bounds.Enclose(MakeBodies(Motion::None).built);
    const Stream stream = BenchmarkDevice::GetStream();
    Bvh bvh = BuildWorlds(bounds);

    TimeWork(state, body_count, [&] { bvh.Refit(stream); });
}

void RebuildWorlds(benchmark::State& state, BvhOptions (*make_options)())
{
    Bounds bounds;
    bounds.Enclose(MakeBodies(Motion::None).built);
    const Stream stream = BenchmarkDevice::GetStream();
    Bvh bvh = BuildWorlds(bounds, make_options());

    TimeWork(state, body_count, [&] { bvh.Rebuild(stream); });
}

void MeasureGrowth(benchmark::State& state)
{
    Bounds bounds;
    bounds.Enclose(MakeBodies(Motion::None).built);
    const Stream stream = BenchmarkDevice::GetStream();
    const Bvh bvh = BuildWorlds(bounds);
    const Array<float> growth = Empty<float>({world_count}, stream.GetDevice());

    TimeWork(state, body_count, [&] { bvh.MeasureGrowth(growth, stream); });
}

void UseMilliseconds(benchmark::internal::Benchmark* registered)
{
    registered->UseManualTime()->Unit(benchmark::kMillisecond);
}

}  // namespace

BENCHMARK(RefitWorlds)->Apply(UseMilliseconds);
BENCHMARK_CAPTURE(RebuildWorlds, plain, GroupByWorld)->Apply(UseMilliseconds);
BENCHMARK_CAPTURE(RebuildWorlds, tracked, TrackWorldGrowth)->Apply(UseMilliseconds);
BENCHMARK(MeasureGrowth)->Apply(UseMilliseconds);
BENCHMARK_CAPTURE(QueryRefitted, none, Motion::None)->Apply(UseMilliseconds);
BENCHMARK_CAPTURE(QueryRebuilt, none, Motion::None)->Apply(UseMilliseconds);
BENCHMARK_CAPTURE(QueryRefitted, drift_1m, Motion::DriftOneMeter)->Apply(UseMilliseconds);
BENCHMARK_CAPTURE(QueryRebuilt, drift_1m, Motion::DriftOneMeter)->Apply(UseMilliseconds);
BENCHMARK_CAPTURE(QueryRefitted, drift_5m, Motion::DriftFiveMeters)->Apply(UseMilliseconds);
BENCHMARK_CAPTURE(QueryRebuilt, drift_5m, Motion::DriftFiveMeters)->Apply(UseMilliseconds);
BENCHMARK_CAPTURE(QueryRefitted, origin, Motion::LeaveTheOrigin)->Apply(UseMilliseconds);
BENCHMARK_CAPTURE(QueryRebuilt, origin, Motion::LeaveTheOrigin)->Apply(UseMilliseconds);
BENCHMARK_CAPTURE(QueryRefitted, pile, Motion::SettleIntoAPile)->Apply(UseMilliseconds);
BENCHMARK_CAPTURE(QueryRebuilt, pile, Motion::SettleIntoAPile)->Apply(UseMilliseconds);
BENCHMARK_CAPTURE(QueryRefitted, spread, Motion::SpreadOut)->Apply(UseMilliseconds);
BENCHMARK_CAPTURE(QueryRebuilt, spread, Motion::SpreadOut)->Apply(UseMilliseconds);
BENCHMARK_CAPTURE(QueryRefitted, fly_away, Motion::OneBodyFliesAway)->Apply(UseMilliseconds);
BENCHMARK_CAPTURE(QueryRebuilt, fly_away, Motion::OneBodyFliesAway)->Apply(UseMilliseconds);

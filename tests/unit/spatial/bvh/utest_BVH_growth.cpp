// SPDX-License-Identifier: BSD-3-Clause

#include <algorithm>
#include <cstdint>
#include <cstring>
#include <limits>
#include <optional>
#include <random>
#include <vector>

#include <gtest/gtest.h>

#include "chrono_compute/runtime/array/Array.h"
#include "chrono_compute/runtime/core/Error.h"
#include "chrono_compute/runtime/device/Capture.h"
#include "chrono_compute/runtime/device/TypedKernel.h"
#include "chrono_compute/spatial/bvh/Bvh.h"
#include "support/DeviceTest.h"
#include "utest_BVH_bvh_kernels.h"

using namespace chrono_compute;

namespace {

constexpr int32_t world_count = 4;
constexpr int32_t boxes_per_world = 64;
constexpr float half_size = 0.1f;
constexpr float room_size = 10.0f;
constexpr float worn_growth = 2.0f;
constexpr float infinity = std::numeric_limits<float>::infinity();

std::vector<Vec3> DrawCenters(int32_t count, const Vec3& size, uint32_t seed)
{
    std::mt19937 generator(seed);
    const auto draw = [&] { return static_cast<float>(generator() % 4096) / 4096.0f; };

    std::vector<Vec3> centers;
    for (int32_t i = 0; i < count; ++i)
        centers.push_back({size.x * draw(), size.y * draw(), size.z * draw()});
    return centers;
}

std::vector<Vec3> DrawRoom(int32_t count, uint32_t seed)
{
    return DrawCenters(count, {room_size, room_size, room_size}, seed);
}

std::vector<Vec3> Shift(std::vector<Vec3> points, float distance)
{
    for (Vec3& point : points)
        point = {point.x + distance, point.y + distance, point.z + distance};
    return points;
}

std::vector<int32_t> NumberWorlds(int32_t worlds)
{
    std::vector<int32_t> groups;
    for (int32_t box = 0; box < worlds * boxes_per_world; ++box)
        groups.push_back(box / boxes_per_world);
    return groups;
}

std::vector<Vec3> SelectWorld(const std::vector<Vec3>& centers, int32_t world)
{
    const auto first = centers.begin() + world * boxes_per_world;
    return {first, first + boxes_per_world};
}

class BVH_growth : public DeviceTest {
  protected:
    static Bvh BuildBvh(
        const std::vector<Vec3>& centers,
        const std::vector<int32_t>& groups,
        int32_t group_count,
        BvhConstructor constructor = BvhConstructor::Lbvh
    )
    {
        BvhOptions options;
        options.constructor = constructor;
        options.groups = Array<int32_t>(groups, GetStream());
        options.group_count = group_count;
        options.track_growth = true;
        return BuildBvh(centers, options);
    }

    static Bvh BuildBvh(const std::vector<Vec3>& centers, const BvhOptions& options)
    {
        return Bvh(
            Array<Vec3>(Shift(centers, -half_size), GetStream()),
            Array<Vec3>(Shift(centers, half_size), GetStream()),
            GetStream(),
            options
        );
    }

    static void Move(const Bvh& bvh, const std::vector<Vec3>& centers)
    {
        Array<Vec3>(bvh.GetLowers()).Assign(Shift(centers, -half_size), GetStream());
        Array<Vec3>(bvh.GetUppers()).Assign(Shift(centers, half_size), GetStream());
    }

    static void Refit(Bvh& bvh, const std::vector<Vec3>& centers)
    {
        Move(bvh, centers);
        bvh.Refit(GetStream());
    }

    static std::vector<float> ListGrowth(const Bvh& bvh)
    {
        const Array<float> growth = Zeros<float, 1>(bvh.GetGroupRoots()->GetShape(), GetStream());
        bvh.MeasureGrowth(growth, GetStream());
        return growth.List(GetStream());
    }

    static std::vector<int32_t> LookUpGroupRoots(const Bvh& bvh)
    {
        const Array<int32_t> roots =
            Zeros<int32_t, 1>(bvh.GetGroupRoots()->GetShape(), GetStream());
        const uint32_t group_count = static_cast<uint32_t>(roots.GetSize());
        Launch(bvh_test::LookUpGroupRoots, {group_count, 1, 1}, {bvh.GetId(), roots}, GetStream());
        return roots.List(GetStream());
    }

    static void ExpectWorn(const Bvh& bvh)
    {
        for (const float growth : ListGrowth(bvh))
            EXPECT_GT(growth, worn_growth);
    }

    static void ExpectUnchanged(const Bvh& bvh)
    {
        for (const float growth : ListGrowth(bvh))
            EXPECT_EQ(growth, 1.0f);
    }
};

class BVH_growth_builds : public BVH_growth,
                          public ::testing::WithParamInterface<BvhConstructor> {};

}  // namespace

TEST_P(BVH_growth_builds, starts_at_one_and_returns_to_it_after_a_rebuild)
{
    const int32_t box_count = world_count * boxes_per_world;
    Bvh bvh = BuildBvh(DrawRoom(box_count, 1), NumberWorlds(world_count), world_count, GetParam());
    ExpectUnchanged(bvh);

    Refit(bvh, DrawRoom(box_count, 2));
    ExpectWorn(bvh);

    bvh.Rebuild(GetStream(), GetParam());
    ExpectUnchanged(bvh);
}

TEST_P(BVH_growth_builds, lists_the_roots_of_the_latest_build)
{
    const std::vector<int32_t> groups = {4, 0, 0, 2, 4, 0, 4, 0};
    constexpr int32_t group_count = 6;
    const int32_t box_count = static_cast<int32_t>(groups.size());
    Bvh bvh = BuildBvh(DrawRoom(box_count, 3), groups, group_count, GetParam());

    const std::vector<int32_t> roots = bvh.GetGroupRoots()->List(GetStream());
    EXPECT_EQ(roots, LookUpGroupRoots(bvh));
    EXPECT_EQ(roots[1], -1);
    EXPECT_GE(roots[2], 0);

    Array<int32_t>(*bvh.GetGroups()).Assign({1, 1, 1, 1, 5, 5, 3, 0}, GetStream());
    bvh.Rebuild(GetStream(), GetParam());
    EXPECT_EQ(bvh.GetGroupRoots()->List(GetStream()), LookUpGroupRoots(bvh));
    EXPECT_NE(bvh.GetGroupRoots()->List(GetStream()), roots);
}

INSTANTIATE_TEST_SUITE_P(
    constructors,
    BVH_growth_builds,
    ::testing::Values(BvhConstructor::Lbvh, BvhConstructor::Sah, BvhConstructor::Median)
);

TEST_F(BVH_growth, notices_boxes_that_leave_the_origin)
{
    const int32_t box_count = world_count * boxes_per_world;
    const std::vector<Vec3> origin(box_count, {0.0f, 0.0f, 0.0f});
    Bvh bvh = BuildBvh(origin, NumberWorlds(world_count), world_count);

    Refit(bvh, DrawRoom(box_count, 4));

    ExpectWorn(bvh);
}

TEST_F(BVH_growth, notices_boxes_that_settle_into_a_smaller_pile)
{
    const int32_t box_count = world_count * boxes_per_world;
    Bvh bvh = BuildBvh(DrawRoom(box_count, 5), NumberWorlds(world_count), world_count);

    Refit(bvh, DrawCenters(box_count, {3.0f, 3.0f, 1.0f}, 6));

    ExpectWorn(bvh);
}

TEST_F(BVH_growth, only_grows_in_the_worlds_that_moved)
{
    constexpr int32_t moved_world = 2;
    std::vector<Vec3> centers = DrawRoom(world_count * boxes_per_world, 7);
    Bvh bvh = BuildBvh(centers, NumberWorlds(world_count), world_count);

    const std::vector<Vec3> moved = DrawRoom(boxes_per_world, 8);
    std::copy(moved.begin(), moved.end(), centers.begin() + moved_world * boxes_per_world);
    Refit(bvh, centers);

    const std::vector<float> growth = ListGrowth(bvh);
    for (int32_t world = 0; world < world_count; ++world)
    {
        SCOPED_TRACE(testing::Message() << "world " << world);
        if (world == moved_world)
            EXPECT_GT(growth[world], worn_growth);
        else
            EXPECT_EQ(growth[world], 1.0f);
    }
}

TEST_F(BVH_growth, gives_one_world_alone_the_same_growth_as_in_a_batch)
{
    const std::vector<Vec3> world_centers = DrawRoom(boxes_per_world, 9);
    std::vector<Vec3> centers;
    for (int32_t world = 0; world < world_count; ++world)
        centers.insert(centers.end(), world_centers.begin(), world_centers.end());
    const std::vector<Vec3> moved = DrawRoom(world_count * boxes_per_world, 10);

    Bvh batch = BuildBvh(centers, NumberWorlds(world_count), world_count);
    Refit(batch, moved);
    std::vector<float> alone;
    for (int32_t world = 0; world < world_count; ++world)
    {
        BvhOptions options;
        options.track_growth = true;
        Bvh bvh = BuildBvh(world_centers, options);
        Refit(bvh, SelectWorld(moved, world));
        alone.push_back(ListGrowth(bvh).at(0));
    }

    EXPECT_EQ(ListGrowth(batch), alone);
}

TEST_F(BVH_growth, has_the_same_bits_on_every_run)
{
    constexpr int32_t many_worlds = 64;
    const int32_t box_count = many_worlds * boxes_per_world;
    const auto measure = [&] {
        Bvh bvh = BuildBvh(DrawRoom(box_count, 11), NumberWorlds(many_worlds), many_worlds);
        Refit(bvh, DrawRoom(box_count, 12));
        return ListGrowth(bvh);
    };

    const std::vector<float> first = measure();
    const std::vector<float> second = measure();

    EXPECT_EQ(std::memcmp(first.data(), second.data(), first.size() * sizeof(float)), 0);
}

TEST_F(BVH_growth, replays_like_an_eager_update)
{
    const int32_t box_count = world_count * boxes_per_world;
    const std::vector<Vec3> built = DrawRoom(box_count, 13);
    const std::vector<Vec3> rebuilt = DrawRoom(box_count, 14);
    const std::vector<Vec3> refitted = DrawRoom(box_count, 15);
    const std::vector<int32_t> groups = NumberWorlds(world_count);
    Bvh replayed = BuildBvh(built, groups, world_count);
    const Array<float> growth = Zeros<float>({world_count}, GetStream());

    CaptureBegin(GetStream());
    replayed.Rebuild(GetStream());
    const Graph rebuild = CaptureEnd(GetStream());
    CaptureBegin(GetStream());
    replayed.Refit(GetStream());
    replayed.MeasureGrowth(growth, GetStream());
    const Graph measure = CaptureEnd(GetStream());

    Move(replayed, rebuilt);
    CaptureLaunch(rebuild, GetStream());
    Move(replayed, refitted);
    CaptureLaunch(measure, GetStream());

    Bvh eager = BuildBvh(rebuilt, groups, world_count);
    Refit(eager, refitted);
    EXPECT_EQ(growth.List(GetStream()), ListGrowth(eager));
}

TEST_F(BVH_growth, treats_empty_worlds_and_single_boxes_as_unchanged)
{
    const std::vector<int32_t> groups = {0, 2, 2};
    constexpr int32_t group_count = 4;
    Bvh bvh = BuildBvh(DrawRoom(3, 16), groups, group_count);

    Refit(bvh, {{0.0f, 0.0f, 0.0f}, {0.0f, 0.0f, 0.0f}, {9.0f, 9.0f, 9.0f}});

    const std::vector<float> growth = ListGrowth(bvh);
    EXPECT_EQ(growth[0], 1.0f);
    EXPECT_EQ(growth[1], 1.0f);
    EXPECT_NE(growth[2], 1.0f);
    EXPECT_EQ(growth[3], 1.0f);
    EXPECT_EQ(ListGrowth(BuildBvh({}, {}, group_count)), std::vector<float>(group_count, 1.0f));
}

TEST_F(BVH_growth, is_infinite_for_boxes_built_without_a_size)
{
    const std::vector<Vec3> points(boxes_per_world, {0.0f, 0.0f, 0.0f});
    const Array<Vec3> bounds(points, GetStream());
    BvhOptions options;
    options.track_growth = true;
    Bvh bvh(bounds, Array<Vec3>(points, GetStream()), GetStream(), options);
    ExpectUnchanged(bvh);

    Refit(bvh, DrawRoom(boxes_per_world, 17));

    EXPECT_EQ(ListGrowth(bvh), std::vector<float>{infinity});
}

TEST_F(BVH_growth, lists_group_roots_without_tracking_growth)
{
    const std::vector<Vec3> centers = DrawRoom(world_count * boxes_per_world, 18);
    EXPECT_FALSE(BuildBvh(centers, BvhOptions{}).GetGroupRoots().has_value());

    BvhOptions options;
    options.groups = Array<int32_t>(NumberWorlds(world_count), GetStream());
    options.group_count = world_count;
    const Bvh bvh = BuildBvh(centers, options);

    EXPECT_FALSE(bvh.TracksGrowth());
    EXPECT_EQ(bvh.GetGroupCount(), world_count);
    EXPECT_EQ(bvh.GetGroupRoots()->List(GetStream()), LookUpGroupRoots(bvh));
}

TEST_F(BVH_growth, rejects_unusable_options_and_arrays)
{
    const std::vector<Vec3> centers = DrawRoom(boxes_per_world, 19);
    const Array<int32_t> groups = Zeros<int32_t>({boxes_per_world}, GetStream());
    const Array<float> growth = Zeros<float>({1}, GetStream());

    BvhOptions count_without_groups;
    count_without_groups.group_count = 1;
    EXPECT_THROW(BuildBvh(centers, count_without_groups), ArgumentError);

    BvhOptions negative_count;
    negative_count.groups = groups;
    negative_count.group_count = -1;
    EXPECT_THROW(BuildBvh(centers, negative_count), ArgumentError);

    BvhOptions options;
    options.groups = groups;
    options.track_growth = true;
    EXPECT_THROW(BuildBvh(centers, options), ArgumentError);

    options.group_count = 2;
    EXPECT_THROW(BuildBvh(centers, options).MeasureGrowth(growth, GetStream()), ArgumentError);
    EXPECT_THROW(BuildBvh(centers, BvhOptions{}).MeasureGrowth(growth, GetStream()), ArgumentError);
}

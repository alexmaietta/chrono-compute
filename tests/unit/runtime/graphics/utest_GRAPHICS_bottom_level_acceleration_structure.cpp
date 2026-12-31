// SPDX-License-Identifier: BSD-3-Clause

#include <cstdint>
#include <optional>
#include <vector>

#include <gtest/gtest.h>

#include "TraceTest.h"
#include "chrono_compute/runtime/core/Error.h"
#include "chrono_compute/runtime/device/Capture.h"
#include "chrono_compute/runtime/graphics/BottomLevelAccelerationStructure.h"

using namespace chrono_compute;
using namespace chrono_compute::graphics;

namespace {

constexpr Vec3 above_origin = {0.25f, 0.25f, 5.0f};

class GRAPHICS_bottom_level_acceleration_structure : public TraceTest {
  protected:
    static float TraceFromAbove(const BottomLevelAccelerationStructure& bottom_level)
    {
        return TraceDown(PlaceOne(bottom_level, identity).GetId(0), above_origin).t;
    }
};

}  // namespace

TEST_F(GRAPHICS_bottom_level_acceleration_structure, rejects_indices_that_are_not_whole_triangles)
{
    const TriangleGeometry partial = {MakeTriangle(0.0f), Array<int32_t>({0, 1}, GetStream())};

    EXPECT_THROW(BottomLevelAccelerationStructure({partial}, {}, GetStream()), ArgumentError);
}

TEST_F(GRAPHICS_bottom_level_acceleration_structure, rejects_indices_of_a_non_index_type)
{
    const TriangleGeometry fractional = {
        MakeTriangle(0.0f), Array<float>({0.0f, 1.0f, 2.0f}, GetStream())
    };

    EXPECT_THROW(BottomLevelAccelerationStructure({fractional}, {}, GetStream()), ArgumentError);
}

TEST_F(GRAPHICS_bottom_level_acceleration_structure, stays_within_the_memory_budget)
{
    const TriangleGeometry triangle = {MakeTriangle(0.0f)};
    GetDevice().Synchronize();
    DeviceConfig config = GetDevice().GetConfig();
    config.memory_budget = GetDevice().GetMemoryReport().used_memory;
    const ScopedDeviceConfig scope(GetDevice(), config);

    EXPECT_THROW(BottomLevelAccelerationStructure({triangle}, {}, GetStream()), OutOfMemoryError);
    EXPECT_LE(GetDevice().GetMemoryReport().used_memory, *config.memory_budget);
}

TEST_F(GRAPHICS_bottom_level_acceleration_structure, traces_uint16_indices)
{
    const TriangleGeometry triangle = {MakeTriangle(0.0f), Array<uint16_t>({0, 1, 2}, GetStream())};
    const BottomLevelAccelerationStructure bottom_level({triangle}, {}, GetStream());

    EXPECT_FLOAT_EQ(TraceFromAbove(bottom_level), 5.0f);
}

TEST_F(GRAPHICS_bottom_level_acceleration_structure, traces_unindexed_points_as_triangles)
{
    const BottomLevelAccelerationStructure bottom_level(
        {TriangleGeometry{MakeTriangle(0.0f)}}, {}, GetStream()
    );

    EXPECT_FLOAT_EQ(TraceFromAbove(bottom_level), 5.0f);
}

TEST_F(GRAPHICS_bottom_level_acceleration_structure, traces_strided_points)
{
    const Array<Vec3> interleaved(
        {{0.0f, 0.0f, 2.0f},
         {9.0f, 9.0f, 9.0f},
         {1.0f, 0.0f, 2.0f},
         {9.0f, 9.0f, 9.0f},
         {0.0f, 1.0f, 2.0f},
         {9.0f, 9.0f, 9.0f}},
        GetStream()
    );
    const AnyArray& untyped = interleaved;
    const Array<Vec3> every_other_point(untyped[{ArraySlice{0, std::nullopt, 2}}]);
    const BottomLevelAccelerationStructure bottom_level(
        {TriangleGeometry{every_other_point, MakeIndices()}}, {}, GetStream()
    );

    EXPECT_FLOAT_EQ(TraceFromAbove(bottom_level), 3.0f);
}

TEST_F(
    GRAPHICS_bottom_level_acceleration_structure,
    builds_from_views_that_start_inside_their_buffers
)
{
    const Array<Vec3> points(
        {{0.0f, 0.0f, 9.0f},
         {1.0f, 0.0f, 9.0f},
         {0.0f, 1.0f, 9.0f},
         {0.0f, 0.0f, 2.0f},
         {1.0f, 0.0f, 2.0f},
         {0.0f, 1.0f, 2.0f}},
        GetStream()
    );
    const Array<int32_t> indices({0, 0, 0, 0, 1, 2}, GetStream());
    const AnyArray& all_points = points;
    const AnyArray& all_indices = indices;
    const ArraySlice second_half = {3, std::nullopt};
    const TriangleGeometry triangle = {
        Array<Vec3>(all_points[{second_half}]), all_indices[{second_half}]
    };

    const BottomLevelAccelerationStructure bottom_level({triangle}, {}, GetStream());

    EXPECT_FLOAT_EQ(TraceFromAbove(bottom_level), 3.0f);
}

TEST_F(GRAPHICS_bottom_level_acceleration_structure, traces_each_of_its_geometries)
{
    const Array<Vec3> far_triangle(
        {{10.0f, 0.0f, 2.0f}, {11.0f, 0.0f, 2.0f}, {10.0f, 1.0f, 2.0f}}, GetStream()
    );
    const BottomLevelAccelerationStructure bottom_level(
        {TriangleGeometry{MakeTriangle(0.0f), MakeIndices()}, TriangleGeometry{far_triangle}},
        {},
        GetStream()
    );
    const uint64_t id = PlaceOne(bottom_level, identity).GetId(0);

    EXPECT_FLOAT_EQ(TraceDown(id, above_origin).t, 5.0f);
    EXPECT_FLOAT_EQ(TraceDown(id, {10.25f, 0.25f, 5.0f}).t, 3.0f);
    EXPECT_EQ(TraceDown(id, {5.0f, 0.25f, 5.0f}).t, miss);
}

TEST_F(GRAPHICS_bottom_level_acceleration_structure, leaves_non_opaque_triangles_to_the_kernel)
{
    const uint32_t force_opaque_rays = 0x1;
    const TriangleGeometry see_through = {MakeTriangle(0.0f), MakeIndices(), false};
    const BottomLevelAccelerationStructure bottom_level({see_through}, {}, GetStream());
    const uint64_t id = PlaceOne(bottom_level, identity).GetId(0);

    EXPECT_EQ(TraceDown(id, above_origin).t, miss);
    EXPECT_FLOAT_EQ(TraceDown(id, above_origin, force_opaque_rays).t, 5.0f);
}

TEST_F(GRAPHICS_bottom_level_acceleration_structure, traces_the_same_when_built_for_speed)
{
    const BottomLevelOptions fast_build = {{BuildPreference::FastBuild, false}};

    EXPECT_FLOAT_EQ(TraceFromAbove(BuildTriangle(0.0f, fast_build)), 5.0f);
}

TEST_F(GRAPHICS_bottom_level_acceleration_structure, traces_the_same_once_compacted)
{
    const BottomLevelOptions compacted = {{}, true};

    EXPECT_FLOAT_EQ(TraceFromAbove(BuildTriangle(0.0f, compacted)), 5.0f);
}

TEST_F(GRAPHICS_bottom_level_acceleration_structure, refits_once_compacted)
{
    const BottomLevelAccelerationStructure bottom_level = BuildTriangle(0.0f, {updatable, true});

    bottom_level.Refit(MakeTriangleGeometries(2.0f), GetStream());

    EXPECT_FLOAT_EQ(TraceFromAbove(bottom_level), 3.0f);
}

TEST_F(GRAPHICS_bottom_level_acceleration_structure, traces_each_bottom_level_of_a_batch)
{
    const std::vector<BottomLevelAccelerationStructure> batch = BuildBottomLevels(
        {MakeTriangleGeometries(0.0f), MakeTriangleGeometries(1.0f)}, {}, GetStream()
    );

    EXPECT_FLOAT_EQ(TraceFromAbove(batch[0]), 5.0f);
    EXPECT_FLOAT_EQ(TraceFromAbove(batch[1]), 4.0f);
}

TEST_F(GRAPHICS_bottom_level_acceleration_structure, compacts_each_bottom_level_of_a_batch)
{
    const std::vector<BottomLevelAccelerationStructure> batch = BuildBottomLevels(
        {MakeTriangleGeometries(0.0f), MakeTriangleGeometries(1.0f)}, {{}, true}, GetStream()
    );

    EXPECT_FLOAT_EQ(TraceFromAbove(batch[0]), 5.0f);
    EXPECT_FLOAT_EQ(TraceFromAbove(batch[1]), 4.0f);
}

TEST_F(GRAPHICS_bottom_level_acceleration_structure, refits_each_bottom_level_of_a_batch)
{
    const std::vector<BottomLevelAccelerationStructure> batch = BuildBottomLevels(
        {MakeTriangleGeometries(0.0f), MakeTriangleGeometries(1.0f)}, {updatable}, GetStream()
    );

    RefitBottomLevels(
        batch, {MakeTriangleGeometries(2.0f), MakeTriangleGeometries(3.0f)}, GetStream()
    );

    EXPECT_FLOAT_EQ(TraceFromAbove(batch[0]), 3.0f);
    EXPECT_FLOAT_EQ(TraceFromAbove(batch[1]), 2.0f);
}

TEST_F(GRAPHICS_bottom_level_acceleration_structure, refits_a_batch_only_with_one_list_each)
{
    const std::vector<BottomLevelAccelerationStructure> batch = BuildBottomLevels(
        {MakeTriangleGeometries(0.0f), MakeTriangleGeometries(1.0f)}, {updatable}, GetStream()
    );

    EXPECT_THROW(
        RefitBottomLevels(batch, {MakeTriangleGeometries(2.0f)}, GetStream()), ArgumentError
    );
}

TEST_F(GRAPHICS_bottom_level_acceleration_structure, refits_a_bottom_level_once_per_batch)
{
    const BottomLevelAccelerationStructure bottom_level = BuildTriangle(0.0f, {updatable});

    EXPECT_THROW(
        RefitBottomLevels(
            {bottom_level, bottom_level},
            {MakeTriangleGeometries(1.0f), MakeTriangleGeometries(2.0f)},
            GetStream()
        ),
        ArgumentError
    );
}

TEST_F(GRAPHICS_bottom_level_acceleration_structure, rebuilds_in_place_keeping_its_id)
{
    const BottomLevelAccelerationStructure bottom_level = BuildTriangle(0.0f);
    const uint64_t id = bottom_level.GetId();

    bottom_level.Rebuild(MakeTriangleGeometries(2.0f), GetStream());

    EXPECT_EQ(bottom_level.GetId(), id);
    EXPECT_FLOAT_EQ(TraceFromAbove(bottom_level), 3.0f);
}

TEST_F(GRAPHICS_bottom_level_acceleration_structure, rebuilds_only_when_not_compacted)
{
    const BottomLevelAccelerationStructure bottom_level = BuildTriangle(0.0f, {{}, true});

    EXPECT_THROW(bottom_level.Rebuild(MakeTriangleGeometries(2.0f), GetStream()), ArgumentError);
}

TEST_F(GRAPHICS_bottom_level_acceleration_structure, clones_into_an_independent_bottom_level)
{
    const BottomLevelAccelerationStructure original = BuildTriangle(0.0f, {updatable});
    const BottomLevelAccelerationStructure clone = original.Clone(GetStream());

    original.Refit(MakeTriangleGeometries(2.0f), GetStream());

    EXPECT_NE(clone.GetId(), original.GetId());
    EXPECT_FLOAT_EQ(TraceFromAbove(original), 3.0f);
    EXPECT_FLOAT_EQ(TraceFromAbove(clone), 5.0f);
}

TEST_F(GRAPHICS_bottom_level_acceleration_structure, clones_compacted_bottom_levels_at_their_size)
{
    const BottomLevelAccelerationStructure compacted = BuildTriangle(0.0f, {{}, true});
    const BottomLevelAccelerationStructure clone = compacted.Clone(GetStream());

    EXPECT_EQ(clone.GetMemorySize(), compacted.GetMemorySize());
    EXPECT_FLOAT_EQ(TraceFromAbove(clone), 5.0f);
}

TEST_F(GRAPHICS_bottom_level_acceleration_structure, takes_no_more_memory_once_compacted)
{
    const BottomLevelAccelerationStructure full = BuildTriangle(0.0f);
    const BottomLevelAccelerationStructure compacted = BuildTriangle(0.0f, {{}, true});

    EXPECT_GT(compacted.GetMemorySize(), 0u);
    EXPECT_LE(compacted.GetMemorySize(), full.GetMemorySize());
}

TEST_F(GRAPHICS_bottom_level_acceleration_structure, replays_refits_like_eager_ones)
{
    Array<Vec3> points = MakeTriangle(0.0f);
    const std::vector<TriangleGeometry> geometries = {{points, MakeIndices()}};
    const BottomLevelAccelerationStructure bottom_level(geometries, {updatable}, GetStream());

    ScopedCapture capture(GetStream());
    bottom_level.Refit(geometries, GetStream());
    const Graph graph = capture.End();

    points.Assign(ListTriangleCorners(2.0f), GetStream());
    CaptureLaunch(graph, GetStream());

    EXPECT_FLOAT_EQ(TraceFromAbove(bottom_level), 3.0f);
}

TEST_F(GRAPHICS_bottom_level_acceleration_structure, replays_rebuilds_like_eager_ones)
{
    Array<Vec3> points = MakeTriangle(0.0f);
    const std::vector<TriangleGeometry> geometries = {{points, MakeIndices()}};
    const BottomLevelAccelerationStructure bottom_level(geometries, {}, GetStream());

    ScopedCapture capture(GetStream());
    bottom_level.Rebuild(geometries, GetStream());
    const Graph graph = capture.End();

    points.Assign(ListTriangleCorners(2.0f), GetStream());
    CaptureLaunch(graph, GetStream());

    EXPECT_FLOAT_EQ(TraceFromAbove(bottom_level), 3.0f);
}

TEST_F(GRAPHICS_bottom_level_acceleration_structure, compacts_only_outside_a_capture)
{
    const ScopedCapture capture(GetStream());

    EXPECT_THROW(BuildTriangle(0.0f, {{}, true}), UnsupportedError);
}

TEST_F(GRAPHICS_bottom_level_acceleration_structure, keeps_its_id_and_follows_refitted_points)
{
    const BottomLevelAccelerationStructure bottom_level = BuildTriangle(0.0f, {updatable});
    const uint64_t id = bottom_level.GetId();

    EXPECT_FLOAT_EQ(TraceFromAbove(bottom_level), 5.0f);

    bottom_level.Refit(MakeTriangleGeometries(2.0f), GetStream());

    EXPECT_EQ(bottom_level.GetId(), id);
    EXPECT_FLOAT_EQ(TraceFromAbove(bottom_level), 3.0f);
}

TEST_F(GRAPHICS_bottom_level_acceleration_structure, refits_only_when_built_with_allow_update)
{
    const BottomLevelAccelerationStructure bottom_level = BuildTriangle(0.0f);

    EXPECT_THROW(bottom_level.Refit(MakeTriangleGeometries(2.0f), GetStream()), ArgumentError);
}

TEST_F(GRAPHICS_bottom_level_acceleration_structure, refits_only_with_as_many_points)
{
    const BottomLevelAccelerationStructure bottom_level = BuildTriangle(0.0f, {updatable});
    const Array<Vec3> fewer_points({{0.0f, 0.0f, 0.0f}}, GetStream());

    EXPECT_THROW(
        bottom_level.Refit({TriangleGeometry{fewer_points, MakeIndices()}}, GetStream()),
        ArgumentError
    );
}

TEST_F(GRAPHICS_bottom_level_acceleration_structure, refits_only_with_geometry_of_its_kind)
{
    const BottomLevelAccelerationStructure bottom_level = BuildTriangle(0.0f, {updatable});
    const Array<Vec3> corner({{0.0f, 0.0f, 0.0f}}, GetStream());

    EXPECT_THROW(bottom_level.Refit({BoxGeometry{corner, corner}}, GetStream()), ArgumentError);
}

TEST_F(GRAPHICS_bottom_level_acceleration_structure, offers_boxes_to_the_kernel_as_candidates)
{
    const Array<Vec3> lowers({{0.0f, 0.0f, 0.0f}, {10.0f, 0.0f, 0.0f}}, GetStream());
    const Array<Vec3> uppers({{1.0f, 1.0f, 1.0f}, {11.0f, 1.0f, 1.0f}}, GetStream());
    const BottomLevelAccelerationStructure boxes({BoxGeometry{lowers, uppers}}, {}, GetStream());
    const uint64_t id = PlaceOne(boxes, identity).GetId(0);

    EXPECT_EQ(TraceDown(id, {0.5f, 0.5f, 5.0f}).primitive, 0);
    EXPECT_EQ(TraceDown(id, {10.5f, 0.5f, 5.0f}).primitive, 1);
    EXPECT_EQ(TraceDown(id, {5.0f, 0.5f, 5.0f}).t, miss);
}

TEST_F(GRAPHICS_bottom_level_acceleration_structure, follows_refitted_boxes)
{
    const Array<Vec3> lower({{0.0f, 0.0f, 0.0f}}, GetStream());
    const Array<Vec3> upper({{1.0f, 1.0f, 1.0f}}, GetStream());
    const Array<Vec3> moved_lower({{5.0f, 0.0f, 0.0f}}, GetStream());
    const Array<Vec3> moved_upper({{6.0f, 1.0f, 1.0f}}, GetStream());
    const BottomLevelAccelerationStructure box(
        {BoxGeometry{lower, upper}}, {updatable}, GetStream()
    );

    box.Refit({BoxGeometry{moved_lower, moved_upper}}, GetStream());

    const uint64_t id = PlaceOne(box, identity).GetId(0);
    EXPECT_EQ(TraceDown(id, {0.5f, 0.5f, 5.0f}).t, miss);
    EXPECT_NE(TraceDown(id, {5.5f, 0.5f, 5.0f}).t, miss);
}

TEST_F(GRAPHICS_bottom_level_acceleration_structure, rejects_boxes_without_matching_uppers)
{
    const Array<Vec3> lowers = Zeros<Vec3>({2}, GetStream());
    const Array<Vec3> uppers = Zeros<Vec3>({1}, GetStream());

    EXPECT_THROW(
        BottomLevelAccelerationStructure({BoxGeometry{lowers, uppers}}, {}, GetStream()),
        ArgumentError
    );
}

// SPDX-License-Identifier: BSD-3-Clause

#include <cmath>
#include <cstdint>
#include <vector>

#include <gtest/gtest.h>

#include "TraceTest.h"
#include "chrono_compute/runtime/array/tape/Tape.h"
#include "chrono_compute/runtime/core/Error.h"
#include "chrono_compute/runtime/device/Capture.h"
#include "chrono_compute/runtime/graphics/BottomLevelAccelerationStructure.h"
#include "chrono_compute/runtime/graphics/InstanceAccelerationStructure.h"

using namespace chrono_compute;
using namespace chrono_compute::graphics;

namespace {

using GRAPHICS_instance_acceleration_structure = TraceTest;

constexpr Vec3 above_origin = {0.25f, 0.25f, 5.0f};
constexpr uint8_t hidden = 0;
constexpr Transform raised = {{0.0f, 0.0f, 3.0f}, {0.0f, 0.0f, 0.0f, 1.0f}};

}  // namespace

TEST_F(GRAPHICS_instance_acceleration_structure, traces_nothing_before_its_first_rebuild)
{
    const InstanceAccelerationStructure instances({BuildTriangle(0.0f)}, {1, 1}, {}, GetStream());

    EXPECT_EQ(TraceDown(instances.GetId(0), above_origin).t, miss);
}

TEST_F(GRAPHICS_instance_acceleration_structure, traces_nothing_without_instances)
{
    const InstanceAccelerationStructure instances({}, {1, 0}, {}, GetStream());
    instances.Rebuild(
        {MakeRows<Transform>({{}}), MakeRows<int32_t>({{}}), MakeRows<uint8_t>({{}})}, GetStream()
    );

    EXPECT_EQ(TraceDown(instances.GetId(0), above_origin).t, miss);
}

TEST_F(GRAPHICS_instance_acceleration_structure, places_instances_at_their_poses)
{
    const float half_turn_sine = std::sqrt(0.5f);
    const Transform shifted = {{10.0f, 0.0f, 1.0f}, {0.0f, 0.0f, 0.0f, 1.0f}};
    const Transform turned = {{0.0f, 20.0f, 0.0f}, {0.0f, 0.0f, half_turn_sine, half_turn_sine}};
    const InstanceAccelerationStructure instances({BuildTriangle(0.0f)}, {1, 3}, {}, GetStream());

    instances.Rebuild(
        {MakeRows<Transform>({{identity, shifted, turned}}),
         MakeRows<int32_t>({{0, 0, 0}}),
         MakeRows<uint8_t>({{visible, visible, visible}})},
        GetStream()
    );

    const TraceHit at_origin = TraceDown(instances.GetId(0), above_origin);
    const TraceHit at_shift = TraceDown(instances.GetId(0), {10.25f, 0.25f, 5.0f});
    const TraceHit at_turn = TraceDown(instances.GetId(0), {-0.25f, 20.25f, 5.0f});
    const TraceHit off_turn = TraceDown(instances.GetId(0), {0.25f, 20.25f, 5.0f});

    EXPECT_FLOAT_EQ(at_origin.t, 5.0f);
    EXPECT_EQ(at_origin.instance, 0);
    EXPECT_FLOAT_EQ(at_shift.t, 4.0f);
    EXPECT_EQ(at_shift.instance, 1);
    EXPECT_FLOAT_EQ(at_turn.t, 5.0f);
    EXPECT_EQ(at_turn.instance, 2);
    EXPECT_EQ(off_turn.t, miss);
}

TEST_F(GRAPHICS_instance_acceleration_structure, keeps_each_structure_to_its_own_instances)
{
    const InstanceAccelerationStructure instances(
        {BuildTriangle(0.0f), BuildTriangle(1.0f)}, {3, 1}, {}, GetStream()
    );

    instances.Rebuild(
        {MakeRows<Transform>({{identity}, {raised}, {identity}}),
         MakeRows<int32_t>({{0}, {0}, {1}}),
         MakeRows<uint8_t>({{visible}, {visible}, {visible}})},
        GetStream()
    );

    EXPECT_FLOAT_EQ(TraceDown(instances.GetId(0), above_origin).t, 5.0f);
    EXPECT_FLOAT_EQ(TraceDown(instances.GetId(1), above_origin).t, 2.0f);
    EXPECT_FLOAT_EQ(TraceDown(instances.GetId(2), above_origin).t, 4.0f);
    EXPECT_EQ(instances.GetIds().List(GetStream()).at(1), instances.GetId(1));
}

TEST_F(GRAPHICS_instance_acceleration_structure, hides_masked_instances_and_unknown_bottom_levels)
{
    const int32_t unknown = 1;
    const InstanceAccelerationStructure instances({BuildTriangle(0.0f)}, {2, 1}, {}, GetStream());

    instances.Rebuild(
        {MakeRows<Transform>({{identity}, {identity}}),
         MakeRows<int32_t>({{0}, {unknown}}),
         MakeRows<uint8_t>({{hidden}, {visible}})},
        GetStream()
    );

    EXPECT_EQ(TraceDown(instances.GetId(0), above_origin).t, miss);
    EXPECT_EQ(TraceDown(instances.GetId(1), above_origin).t, miss);
}

TEST_F(GRAPHICS_instance_acceleration_structure, follows_poses_when_rebuilt)
{
    const InstanceAccelerationStructure instances = PlaceOne(BuildTriangle(0.0f), identity);

    instances.Rebuild(
        {MakeRows<Transform>({{raised}}), MakeRows<int32_t>({{0}}), MakeRows<uint8_t>({{visible}})},
        GetStream()
    );

    EXPECT_FLOAT_EQ(TraceDown(instances.GetId(0), above_origin).t, 2.0f);
}

TEST_F(GRAPHICS_instance_acceleration_structure, rebuilds_only_the_listed_structures)
{
    static constexpr size_t structure_count = 12;
    constexpr int32_t listed = 3;
    const InstanceAccelerationStructure instances(
        {BuildTriangle(0.0f)}, {structure_count, 1}, {}, GetStream()
    );
    const auto make_inputs = [](const Transform& pose) {
        return InstanceInputs{
            MakeRows<Transform>(std::vector<std::vector<Transform>>(structure_count, {pose})),
            MakeRows<int32_t>(std::vector<std::vector<int32_t>>(structure_count, {0})),
            MakeRows<uint8_t>(std::vector<std::vector<uint8_t>>(structure_count, {visible})),
        };
    };
    instances.Rebuild(make_inputs(identity), GetStream());

    instances.RebuildStructures(make_inputs(raised), {listed, listed}, GetStream());

    EXPECT_FLOAT_EQ(TraceDown(instances.GetId(listed), above_origin).t, 2.0f);
    EXPECT_FLOAT_EQ(TraceDown(instances.GetId(listed + 1), above_origin).t, 5.0f);
    EXPECT_THROW(
        instances.RebuildStructures(make_inputs(raised), {structure_count}, GetStream()),
        ArgumentError
    );
}

TEST_F(GRAPHICS_instance_acceleration_structure, follows_poses_when_refitted)
{
    const InstanceAccelerationStructure instances(
        {BuildTriangle(0.0f)}, {1, 1}, updatable, GetStream()
    );
    instances.Rebuild(
        {MakeRows<Transform>({{identity}}),
         MakeRows<int32_t>({{0}}),
         MakeRows<uint8_t>({{visible}})},
        GetStream()
    );

    instances.Refit(MakeRows<Transform>({{raised}}), GetStream());

    EXPECT_FLOAT_EQ(TraceDown(instances.GetId(0), above_origin).t, 2.0f);
}

TEST_F(GRAPHICS_instance_acceleration_structure, refits_only_the_listed_structures)
{
    static constexpr size_t structure_count = 12;
    constexpr int32_t listed = 3;
    const auto make_inputs = [](const Transform& pose) {
        return InstanceInputs{
            MakeRows<Transform>(std::vector<std::vector<Transform>>(structure_count, {pose})),
            MakeRows<int32_t>(std::vector<std::vector<int32_t>>(structure_count, {0})),
            MakeRows<uint8_t>(std::vector<std::vector<uint8_t>>(structure_count, {visible})),
        };
    };
    const InstanceAccelerationStructure instances(
        {BuildTriangle(0.0f)}, {structure_count, 1}, updatable, GetStream()
    );
    instances.Rebuild(make_inputs(identity), GetStream());

    instances.RefitStructures(make_inputs(raised), {listed, listed}, GetStream());

    EXPECT_FLOAT_EQ(TraceDown(instances.GetId(listed), above_origin).t, 2.0f);
    EXPECT_FLOAT_EQ(TraceDown(instances.GetId(listed + 1), above_origin).t, 5.0f);
    EXPECT_THROW(
        instances.RefitStructures(make_inputs(raised), {structure_count}, GetStream()),
        ArgumentError
    );

    const InstanceAccelerationStructure fixed(
        {BuildTriangle(0.0f)}, {structure_count, 1}, {}, GetStream()
    );
    EXPECT_THROW(fixed.RefitStructures(make_inputs(raised), {listed}, GetStream()), ArgumentError);
}

TEST_F(GRAPHICS_instance_acceleration_structure, refits_masks_and_bottom_levels_along_with_poses)
{
    constexpr int32_t unknown = 7;
    const InstanceAccelerationStructure instances(
        {BuildTriangle(0.0f), BuildTriangle(1.0f)}, {1, 1}, updatable, GetStream()
    );
    const auto refit = [&](const Transform& pose, int32_t bottom_level, uint8_t mask) {
        instances.Refit(
            {MakeRows<Transform>({{pose}}),
             MakeRows<int32_t>({{bottom_level}}),
             MakeRows<uint8_t>({{mask}})},
            GetStream()
        );
        return TraceDown(instances.GetId(0), above_origin).t;
    };

    EXPECT_FLOAT_EQ(refit(identity, 0, visible), 5.0f);
    EXPECT_EQ(refit(identity, unknown, visible), miss);
    EXPECT_FLOAT_EQ(refit(raised, 1, visible), 1.0f);
    EXPECT_EQ(refit(raised, 1, hidden), miss);
}

TEST_F(GRAPHICS_instance_acceleration_structure, follows_poses_on_streams_of_every_kernel_queue)
{
    const InstanceAccelerationStructure instances(
        {BuildTriangle(0.0f)}, {1, 1}, updatable, GetStream()
    );
    const Array<Transform, 2> poses = MakeRows<Transform>({{identity}});
    const InstanceInputs inputs = {poses, MakeRows<int32_t>({{0}}), MakeRows<uint8_t>({{visible}})};

    GetStream().Synchronize();

    for (const QueueKind queue_kind : {QueueKind::Compute, QueueKind::Graphics})
    {
        const Stream stream(GetDevice(), {queue_kind});
        for (const float height : {1.0f, 2.0f})
        {
            Array<Transform, 2> moved = poses;
            moved.Assign({{{0.0f, 0.0f, height}, {0.0f, 0.0f, 0.0f, 1.0f}}}, stream);
            instances.Rebuild(inputs, stream);
            stream.Synchronize();
            EXPECT_FLOAT_EQ(TraceDown(instances.GetId(0), above_origin).t, 5.0f - height);

            moved.Assign({identity}, stream);
            instances.Refit(inputs, stream);
            stream.Synchronize();
            EXPECT_FLOAT_EQ(TraceDown(instances.GetId(0), above_origin).t, 5.0f);
        }
    }
}

TEST_F(GRAPHICS_instance_acceleration_structure, stretches_instances_by_their_scales)
{
    const Transform shifted = {{10.0f, 0.0f, 0.0f}, {0.0f, 0.0f, 0.0f, 1.0f}};
    const InstanceAccelerationStructure instances({BuildTriangle(1.0f)}, {1, 2}, {}, GetStream());
    InstanceInputs inputs = {
        MakeRows<Transform>({{identity, shifted}}),
        MakeRows<int32_t>({{0, 0}}),
        MakeRows<uint8_t>({{visible, visible}}),
    };
    inputs.scales = MakeRows<Vec3>({{{1.0f, 1.0f, 2.0f}, {4.0f, 4.0f, 1.0f}}});

    instances.Rebuild(inputs, GetStream());

    EXPECT_FLOAT_EQ(TraceDown(instances.GetId(0), above_origin).t, 3.0f);
    EXPECT_FLOAT_EQ(TraceDown(instances.GetId(0), {13.0f, 0.25f, 5.0f}).t, 4.0f);
}

TEST_F(GRAPHICS_instance_acceleration_structure, keeps_or_resets_scales_when_refitted)
{
    const InstanceAccelerationStructure instances(
        {BuildTriangle(1.0f)}, {1, 1}, updatable, GetStream()
    );
    InstanceInputs inputs = {
        MakeRows<Transform>({{identity}}),
        MakeRows<int32_t>({{0}}),
        MakeRows<uint8_t>({{visible}}),
    };
    inputs.scales = MakeRows<Vec3>({{{1.0f, 1.0f, 2.0f}}});
    instances.Rebuild(inputs, GetStream());

    instances.Refit(
        MakeRows<Transform>({{identity}}), MakeRows<Vec3>({{{1.0f, 1.0f, 3.0f}}}), GetStream()
    );
    const float scaled = TraceDown(instances.GetId(0), above_origin).t;

    instances.Refit(MakeRows<Transform>({{identity}}), GetStream());
    const float unscaled = TraceDown(instances.GetId(0), above_origin).t;

    EXPECT_FLOAT_EQ(scaled, 2.0f);
    EXPECT_FLOAT_EQ(unscaled, 4.0f);
}

TEST_F(GRAPHICS_instance_acceleration_structure, replays_rebuilds_like_eager_ones)
{
    const InstanceAccelerationStructure instances({BuildTriangle(0.0f)}, {1, 1}, {}, GetStream());
    Array<Transform, 2> poses = MakeRows<Transform>({{identity}});

    ScopedCapture capture(GetStream());
    instances.Rebuild(
        {poses, MakeRows<int32_t>({{0}}), MakeRows<uint8_t>({{visible}})}, GetStream()
    );
    const Graph graph = capture.End();

    poses.Assign({raised}, GetStream());
    CaptureLaunch(graph, GetStream());

    EXPECT_FLOAT_EQ(TraceDown(instances.GetId(0), above_origin).t, 2.0f);
}

TEST_F(GRAPHICS_instance_acceleration_structure, replays_refits_like_eager_ones)
{
    const InstanceAccelerationStructure instances(
        {BuildTriangle(0.0f)}, {1, 1}, updatable, GetStream()
    );
    Array<Transform, 2> poses = MakeRows<Transform>({{identity}});
    instances.Rebuild(
        {poses, MakeRows<int32_t>({{0}}), MakeRows<uint8_t>({{visible}})}, GetStream()
    );

    ScopedCapture capture(GetStream());
    instances.Refit(poses, GetStream());
    const Graph graph = capture.End();

    poses.Assign({raised}, GetStream());
    CaptureLaunch(graph, GetStream());

    EXPECT_FLOAT_EQ(TraceDown(instances.GetId(0), above_origin).t, 2.0f);
}

TEST_F(GRAPHICS_instance_acceleration_structure, reports_the_memory_of_every_structure)
{
    const BottomLevelAccelerationStructure triangle = BuildTriangle(0.0f);
    const InstanceAccelerationStructure one({triangle}, {1, 4}, {}, GetStream());
    const InstanceAccelerationStructure two({triangle}, {2, 4}, {}, GetStream());

    EXPECT_GT(one.GetMemorySize(), 0u);
    EXPECT_EQ(two.GetMemorySize(), 2 * one.GetMemorySize());
}

TEST_F(GRAPHICS_instance_acceleration_structure, refits_only_when_built_with_allow_update)
{
    const InstanceAccelerationStructure instances = PlaceOne(BuildTriangle(0.0f), identity);

    EXPECT_THROW(instances.Refit(MakeRows<Transform>({{raised}}), GetStream()), ArgumentError);
}

TEST_F(GRAPHICS_instance_acceleration_structure, reports_the_low_bits_of_custom_indices)
{
    const int32_t past_custom_index_bits = (1 << 24) + 5;
    const InstanceAccelerationStructure instances({BuildTriangle(0.0f)}, {2, 1}, {}, GetStream());

    instances.Rebuild(
        {MakeRows<Transform>({{identity}, {identity}}),
         MakeRows<int32_t>({{0}, {0}}),
         MakeRows<uint8_t>({{visible}, {visible}}),
         MakeRows<int32_t>({{7}, {past_custom_index_bits}})},
        GetStream()
    );

    EXPECT_EQ(TraceDown(instances.GetId(0), above_origin).custom_index, 7);
    EXPECT_EQ(TraceDown(instances.GetId(1), above_origin).custom_index, 5);
}

TEST_F(GRAPHICS_instance_acceleration_structure, overrides_opacity_per_instance)
{
    const TriangleGeometry see_through = {MakeTriangle(0.0f), MakeIndices(), false};
    const BottomLevelAccelerationStructure non_opaque({see_through}, {}, GetStream());
    const InstanceAccelerationStructure instances(
        {BuildTriangle(0.0f), non_opaque}, {2, 1}, {}, GetStream()
    );

    instances.Rebuild(
        {MakeRows<Transform>({{identity}, {identity}}),
         MakeRows<int32_t>({{0}, {1}}),
         MakeRows<uint8_t>({{visible}, {visible}}),
         std::nullopt,
         MakeRows<uint8_t>(
             {{static_cast<uint8_t>(InstanceFlags::ForceNonOpaque)},
              {static_cast<uint8_t>(InstanceFlags::ForceOpaque)}}
         )},
        GetStream()
    );

    EXPECT_EQ(TraceDown(instances.GetId(0), above_origin).t, miss);
    EXPECT_FLOAT_EQ(TraceDown(instances.GetId(1), above_origin).t, 5.0f);
}

TEST_F(GRAPHICS_instance_acceleration_structure, culls_by_facing_unless_told_not_to)
{
    const uint32_t cull_back_facing_rays = 0x10;
    const InstanceAccelerationStructure instances({BuildTriangle(0.0f)}, {3, 1}, {}, GetStream());

    instances.Rebuild(
        {MakeRows<Transform>({{identity}, {identity}, {identity}}),
         MakeRows<int32_t>({{0}, {0}, {0}}),
         MakeRows<uint8_t>({{visible}, {visible}, {visible}}),
         std::nullopt,
         MakeRows<uint8_t>(
             {{static_cast<uint8_t>(InstanceFlags::None)},
              {static_cast<uint8_t>(InstanceFlags::FlipFacing)},
              {static_cast<uint8_t>(InstanceFlags::DisableCulling)}}
         )},
        GetStream()
    );

    const bool sees_as_built =
        TraceDown(instances.GetId(0), above_origin, cull_back_facing_rays).t != miss;
    const bool sees_flipped =
        TraceDown(instances.GetId(1), above_origin, cull_back_facing_rays).t != miss;

    EXPECT_NE(sees_as_built, sees_flipped);
    EXPECT_FLOAT_EQ(TraceDown(instances.GetId(2), above_origin, cull_back_facing_rays).t, 5.0f);
}

TEST_F(GRAPHICS_instance_acceleration_structure, rejects_inputs_of_another_shape)
{
    const InstanceAccelerationStructure instances({BuildTriangle(0.0f)}, {1, 2}, {}, GetStream());

    EXPECT_THROW(
        instances.Rebuild(
            {MakeRows<Transform>({{identity}}),
             MakeRows<int32_t>({{0, 0}}),
             MakeRows<uint8_t>({{visible, visible}})},
            GetStream()
        ),
        ArgumentError
    );
}

TEST_F(GRAPHICS_instance_acceleration_structure, rejects_scales_of_another_shape)
{
    const InstanceAccelerationStructure instances(
        {BuildTriangle(0.0f)}, {1, 2}, updatable, GetStream()
    );
    const Array<Transform, 2> poses = MakeRows<Transform>({{identity, identity}});
    const Array<Vec3, 2> one_scale = MakeRows<Vec3>({{{1.0f, 1.0f, 1.0f}}});
    InstanceInputs inputs = {
        poses,
        MakeRows<int32_t>({{0, 0}}),
        MakeRows<uint8_t>({{visible, visible}}),
    };
    inputs.scales = one_scale;

    EXPECT_THROW(instances.Rebuild(inputs, GetStream()), ArgumentError);
    EXPECT_THROW(instances.Refit(poses, one_scale, GetStream()), ArgumentError);
}

TEST_F(GRAPHICS_instance_acceleration_structure, rejects_ids_outside_its_structures)
{
    const InstanceAccelerationStructure instances({}, {2, 0}, {}, GetStream());

    EXPECT_THROW(instances.GetId(2), ArgumentError);
}

TEST_F(GRAPHICS_instance_acceleration_structure, rejects_negative_counts)
{
    EXPECT_THROW(InstanceAccelerationStructure({}, {-1, 0}, {}, GetStream()), ArgumentError);
}

TEST_F(GRAPHICS_instance_acceleration_structure, builds_while_a_tape_records)
{
    Tape tape;
    const ScopedTape recording(tape);

    EXPECT_NO_THROW(PlaceOne(BuildTriangle(0.0f), identity));
}

TEST_F(GRAPHICS_instance_acceleration_structure, follows_a_replaced_bottom_level)
{
    InstanceAccelerationStructure instances(
        {BuildTriangle(0.0f), BuildTriangle(1.0f)}, {1, 1}, updatable, GetStream()
    );
    const InstanceInputs inputs = {
        MakeRows<Transform>({{identity}}), MakeRows<int32_t>({{1}}), MakeRows<uint8_t>({{visible}})
    };
    instances.Rebuild(inputs, GetStream());
    const uint64_t id = instances.GetId(0);
    EXPECT_FLOAT_EQ(TraceDown(id, above_origin).t, 4.0f);

    instances.ReplaceBottomLevel(1, BuildTriangle(2.0f), GetStream());
    instances.Rebuild(inputs, GetStream());
    EXPECT_FLOAT_EQ(TraceDown(id, above_origin).t, 3.0f);

    instances.ReplaceBottomLevel(1, BuildTriangle(3.0f), GetStream());
    instances.Refit(inputs, GetStream());
    EXPECT_FLOAT_EQ(TraceDown(id, above_origin).t, 2.0f);
}

TEST_F(GRAPHICS_instance_acceleration_structure, rejects_replacements_it_cannot_make)
{
    InstanceAccelerationStructure instances({BuildTriangle(0.0f)}, {1, 1}, {}, GetStream());
    const BottomLevelAccelerationStructure triangle = BuildTriangle(1.0f);

    EXPECT_THROW(instances.ReplaceBottomLevel(1, triangle, GetStream()), ArgumentError);

    const ScopedCapture capture(GetStream());
    EXPECT_THROW(instances.ReplaceBottomLevel(0, triangle, GetStream()), UnsupportedError);
}

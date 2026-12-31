// SPDX-License-Identifier: BSD-3-Clause

#include <memory>

#include <gtest/gtest.h>

#include "chrono_compute/runtime/backends/IBuffer.h"
#include "chrono_compute/runtime/backends/ICommandList.h"
#include "chrono_compute/runtime/backends/IDevice.h"
#include "chrono_compute/runtime/backends/IRayTracing.h"
#include "chrono_compute/runtime/core/Error.h"
#include "support/DeviceTest.h"

using namespace chrono_compute;

namespace {

using BACKENDS_ray_tracing_support = DeviceTest;

class BACKENDS_ray_tracing : public DeviceTest {
  protected:
    void SetUp() override
    {
        if (!GetDevice().SupportsRayTracing())
            GTEST_SKIP() << "Needs ray tracing";
    }
};

struct InstanceBuildCase {
    size_t offset;
    size_t buffer_size;
    AccelerationStructureBuildMode mode = AccelerationStructureBuildMode::Build;
    size_t scratch_offset = 0;
};

void BuildOneInstance(const InstanceBuildCase& build, IDevice& backend)
{
    IRayTracing& ray_tracing = backend.GetRayTracing();
    const std::unique_ptr<IAccelerationStructure> structure =
        ray_tracing.CreateAccelerationStructure(InstanceListDesc{1});
    const std::unique_ptr<IBuffer> instances =
        backend.CreateBuffer({build.buffer_size, MemoryType::DeviceLocal});
    const std::unique_ptr<IBuffer> scratch =
        backend.CreateBuffer({structure->GetScratchSize(build.mode), MemoryType::DeviceLocal});
    const std::unique_ptr<ICommandList> commands =
        backend.CreateCommandList(QueueKind::Compute, CommandListUsage::Once);

    ray_tracing.BuildAccelerationStructures(
        *commands,
        {InstanceBuild{
            *structure, {*instances, build.offset}, {*scratch, build.scratch_offset}, build.mode
        }}
    );
}

void BuildOneBoxAt(size_t offset, IDevice& backend)
{
    IRayTracing& ray_tracing = backend.GetRayTracing();
    const std::unique_ptr<IAccelerationStructure> structure =
        ray_tracing.CreateAccelerationStructure(BoxSetDesc{{{1}}});
    const std::unique_ptr<IBuffer> boxes =
        backend.CreateBuffer({2 * sizeof(BoxBounds), MemoryType::DeviceLocal});
    const std::unique_ptr<IBuffer> scratch = backend.CreateBuffer(
        {structure->GetScratchSize(AccelerationStructureBuildMode::Build), MemoryType::DeviceLocal}
    );
    const std::unique_ptr<ICommandList> commands =
        backend.CreateCommandList(QueueKind::Compute, CommandListUsage::Once);

    ray_tracing.BuildAccelerationStructures(
        *commands, {BoxBuild{*structure, {{*boxes, offset}}, {*scratch, 0}}}
    );
}

}  // namespace

TEST_F(BACKENDS_ray_tracing_support, serves_ray_tracing_only_on_devices_that_support_it)
{
    IDevice& backend = GetDevice().GetBackend();

    if (GetDevice().SupportsRayTracing())
        EXPECT_NO_THROW(backend.GetRayTracing());
    else
        EXPECT_THROW(backend.GetRayTracing(), UnsupportedError);
}

TEST_F(BACKENDS_ray_tracing, rejects_triangles_without_vertices)
{
    const TriangleMeshDesc triangles_without_vertices = {
        {{0, sizeof(float[3]), TriangleIndexFormat::UInt32, 1}}
    };
    IRayTracing& ray_tracing = GetDevice().GetBackend().GetRayTracing();

    EXPECT_THROW(
        ray_tracing.CreateAccelerationStructure(triangles_without_vertices), ArgumentError
    );
}

TEST_F(BACKENDS_ray_tracing, rejects_vertex_strides_between_whole_floats)
{
    const size_t between_floats = sizeof(float[3]) + 2;
    const TriangleMeshDesc unaligned_vertices = {
        {{3, between_floats, TriangleIndexFormat::None, 1}}
    };
    IRayTracing& ray_tracing = GetDevice().GetBackend().GetRayTracing();

    EXPECT_THROW(ray_tracing.CreateAccelerationStructure(unaligned_vertices), ArgumentError);
}

TEST_F(BACKENDS_ray_tracing, rejects_unindexed_triangles_without_enough_vertices)
{
    const TriangleMeshDesc two_triangles_of_three_vertices = {
        {{3, sizeof(float[3]), TriangleIndexFormat::None, 2}}
    };
    IRayTracing& ray_tracing = GetDevice().GetBackend().GetRayTracing();

    EXPECT_THROW(
        ray_tracing.CreateAccelerationStructure(two_triangles_of_three_vertices), ArgumentError
    );
}

TEST_F(BACKENDS_ray_tracing, rejects_bottom_levels_without_geometries)
{
    IRayTracing& ray_tracing = GetDevice().GetBackend().GetRayTracing();

    EXPECT_THROW(ray_tracing.CreateAccelerationStructure(TriangleMeshDesc{}), ArgumentError);
    EXPECT_THROW(ray_tracing.CreateAccelerationStructure(BoxSetDesc{}), ArgumentError);
}

TEST_F(BACKENDS_ray_tracing, rejects_instances_off_their_alignment)
{
    const size_t two_instances = 2 * sizeof(AccelerationStructureInstance);

    EXPECT_THROW(BuildOneInstance({8, two_instances}, GetDevice().GetBackend()), ArgumentError);
}

TEST_F(BACKENDS_ray_tracing, rejects_instances_past_the_end_of_their_buffer)
{
    const size_t one_instance = sizeof(AccelerationStructureInstance);

    EXPECT_THROW(
        BuildOneInstance({one_instance, one_instance}, GetDevice().GetBackend()), ArgumentError
    );
}

TEST_F(BACKENDS_ray_tracing, rejects_scratch_past_the_end_of_its_buffer)
{
    const size_t one_instance = sizeof(AccelerationStructureInstance);
    const InstanceBuildCase shifted_scratch = {
        0, one_instance, AccelerationStructureBuildMode::Build, 1
    };

    EXPECT_THROW(BuildOneInstance(shifted_scratch, GetDevice().GetBackend()), ArgumentError);
}

TEST_F(BACKENDS_ray_tracing, rejects_updates_of_structures_built_without_allow_update)
{
    const size_t one_instance = sizeof(AccelerationStructureInstance);
    const InstanceBuildCase update = {0, one_instance, AccelerationStructureBuildMode::Update};

    EXPECT_THROW(BuildOneInstance(update, GetDevice().GetBackend()), ArgumentError);
}

TEST_F(BACKENDS_ray_tracing, builds_boxes_only_from_aligned_inputs)
{
    const size_t aligned = sizeof(float[2]);
    const size_t unaligned = sizeof(float);

    EXPECT_NO_THROW(BuildOneBoxAt(aligned, GetDevice().GetBackend()));
    EXPECT_THROW(BuildOneBoxAt(unaligned, GetDevice().GetBackend()), ArgumentError);
}

TEST_F(BACKENDS_ray_tracing, compacts_only_structures_built_with_allow_compaction)
{
    IDevice& backend = GetDevice().GetBackend();
    IRayTracing& ray_tracing = backend.GetRayTracing();
    const std::unique_ptr<IAccelerationStructure> structure =
        ray_tracing.CreateAccelerationStructure(InstanceListDesc{1});
    const std::unique_ptr<ICommandList> commands =
        backend.CreateCommandList(QueueKind::Compute, CommandListUsage::Once);

    EXPECT_THROW(ray_tracing.WriteCompactedSize(*commands, *structure), ArgumentError);
    EXPECT_THROW(structure->GetCompactedSize(), ArgumentError);
    EXPECT_THROW(
        ray_tracing.CreateAccelerationStructureCopy(
            *structure, AccelerationStructureCopyMode::Compact
        ),
        ArgumentError
    );
}

TEST_F(BACKENDS_ray_tracing, clones_into_a_structure_of_the_same_size)
{
    IRayTracing& ray_tracing = GetDevice().GetBackend().GetRayTracing();
    const std::unique_ptr<IAccelerationStructure> source =
        ray_tracing.CreateAccelerationStructure(InstanceListDesc{1});
    const std::unique_ptr<IAccelerationStructure> clone =
        ray_tracing.CreateAccelerationStructureCopy(*source, AccelerationStructureCopyMode::Clone);

    EXPECT_EQ(clone->GetMemorySize(), source->GetMemorySize());
    EXPECT_NE(clone->GetHandle(), source->GetHandle());
}

TEST_F(BACKENDS_ray_tracing, rejects_copies_into_smaller_structures)
{
    const uint32_t many_instances = 1024;
    IDevice& backend = GetDevice().GetBackend();
    IRayTracing& ray_tracing = backend.GetRayTracing();
    const std::unique_ptr<IAccelerationStructure> large =
        ray_tracing.CreateAccelerationStructure(InstanceListDesc{many_instances});
    const std::unique_ptr<IAccelerationStructure> small =
        ray_tracing.CreateAccelerationStructure(InstanceListDesc{1});
    const std::unique_ptr<ICommandList> commands =
        backend.CreateCommandList(QueueKind::Compute, CommandListUsage::Once);

    EXPECT_THROW(
        ray_tracing.CopyAccelerationStructure(
            *commands, *large, *small, AccelerationStructureCopyMode::Clone
        ),
        ArgumentError
    );
}

TEST_F(BACKENDS_ray_tracing, rejects_builds_inside_a_conditional_dispatch)
{
    IDevice& backend = GetDevice().GetBackend();
    IRayTracing& ray_tracing = backend.GetRayTracing();
    const std::unique_ptr<IBuffer> buffer = backend.CreateBuffer({16, MemoryType::DeviceLocal});
    const std::unique_ptr<IAccelerationStructure> structure =
        ray_tracing.CreateAccelerationStructure(InstanceListDesc{1});
    const std::unique_ptr<ICommandList> commands =
        backend.CreateCommandList(QueueKind::Compute, CommandListUsage::Once);

    commands->BeginConditionalDispatch({*buffer, 0});

    EXPECT_THROW(
        ray_tracing.BuildAccelerationStructures(
            *commands, {InstanceBuild{*structure, {*buffer, 0}, {*buffer, 0}}}
        ),
        UnsupportedError
    );
}

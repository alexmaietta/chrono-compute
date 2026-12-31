// SPDX-License-Identifier: BSD-3-Clause

#include "chrono_compute/runtime/backends/vulkan/VulkanRayTracing.h"

#include <utility>

namespace chrono_compute {

namespace {

const VulkanAccelerationStructure& ToVulkan(const IAccelerationStructure& structure)
{
    return static_cast<const VulkanAccelerationStructure&>(structure);
}

VulkanCommandList& OpenForRayTracing(ICommandList& commands)
{
    VulkanCommandList& vulkan_commands = static_cast<VulkanCommandList&>(commands);
    vulkan_commands.RequireUngated("Acceleration structure commands");
    vulkan_commands.RequireKernelQueue("Acceleration structure commands");
    return vulkan_commands;
}

}  // namespace

VulkanRayTracing::VulkanRayTracing(std::shared_ptr<const VulkanContext> context)
    : m_context(std::move(context))
{
}

std::unique_ptr<IAccelerationStructure> VulkanRayTracing::CreateAccelerationStructure(
    const TriangleMeshDesc& desc
)
{
    return VulkanAccelerationStructure::CreateTriangles(m_context, desc);
}

std::unique_ptr<IAccelerationStructure> VulkanRayTracing::CreateAccelerationStructure(
    const BoxSetDesc& desc
)
{
    return VulkanAccelerationStructure::CreateBoxes(m_context, desc);
}

std::unique_ptr<IAccelerationStructure> VulkanRayTracing::CreateAccelerationStructure(
    const InstanceListDesc& desc
)
{
    return VulkanAccelerationStructure::CreateInstances(m_context, desc);
}

std::unique_ptr<IAccelerationStructure> VulkanRayTracing::CreateAccelerationStructureCopy(
    const IAccelerationStructure& source,
    AccelerationStructureCopyMode mode
)
{
    return VulkanAccelerationStructure::CreateCopy(ToVulkan(source), mode);
}

void VulkanRayTracing::BuildAccelerationStructures(
    ICommandList& commands,
    const std::vector<TriangleBuild>& builds
)
{
    VulkanCommandList& vulkan_commands = OpenForRayTracing(commands);

    std::vector<PendingBuild> pending;
    for (const TriangleBuild& build : builds)
    {
        const VulkanAccelerationStructure& target = ToVulkan(build.target);
        pending.push_back(
            {target, target.DescribeTriangles(build.geometries), build.scratch, build.mode}
        );
    }
    RecordBuilds(vulkan_commands, pending);
}

void VulkanRayTracing::BuildAccelerationStructures(
    ICommandList& commands,
    const std::vector<BoxBuild>& builds
)
{
    VulkanCommandList& vulkan_commands = OpenForRayTracing(commands);

    std::vector<PendingBuild> pending;
    for (const BoxBuild& build : builds)
    {
        const VulkanAccelerationStructure& target = ToVulkan(build.target);
        pending.push_back(
            {target, target.DescribeBoxes(build.geometries), build.scratch, build.mode}
        );
    }
    RecordBuilds(vulkan_commands, pending);
}

void VulkanRayTracing::BuildAccelerationStructures(
    ICommandList& commands,
    const std::vector<InstanceBuild>& builds
)
{
    VulkanCommandList& vulkan_commands = OpenForRayTracing(commands);

    std::vector<PendingBuild> pending;
    for (const InstanceBuild& build : builds)
    {
        const VulkanAccelerationStructure& target = ToVulkan(build.target);
        pending.push_back(
            {target, target.DescribeInstances(build.instances), build.scratch, build.mode}
        );
    }
    RecordBuilds(vulkan_commands, pending);
}

void VulkanRayTracing::WriteCompactedSize(
    ICommandList& commands,
    const IAccelerationStructure& structure
)
{
    VulkanCommandList& vulkan_commands = OpenForRayTracing(commands);
    const VulkanAccelerationStructure& measured = ToVulkan(structure);
    const VkQueryPool query = measured.GetCompactedSizeQuery();
    const VkAccelerationStructureKHR handle = measured.GetStructure();

    const VkCommandBuffer command_buffer = vulkan_commands.BeginCommand(
        {VK_PIPELINE_STAGE_ACCELERATION_STRUCTURE_BUILD_BIT_KHR,
         VK_ACCESS_ACCELERATION_STRUCTURE_READ_BIT_KHR,
         0}
    );
    vkCmdResetQueryPool(command_buffer, query, 0, 1);
    m_context->GetRayTracingFunctions().cmd_write_acceleration_structure_properties(
        command_buffer,
        1,
        &handle,
        VK_QUERY_TYPE_ACCELERATION_STRUCTURE_COMPACTED_SIZE_KHR,
        query,
        0
    );
}

void VulkanRayTracing::CopyAccelerationStructure(
    ICommandList& commands,
    const IAccelerationStructure& source,
    IAccelerationStructure& target,
    AccelerationStructureCopyMode mode
)
{
    VulkanCommandList& vulkan_commands = OpenForRayTracing(commands);
    const VkCopyAccelerationStructureInfoKHR copy =
        ToVulkan(target).DescribeCopy(ToVulkan(source), mode);

    const VulkanCommandAccess access = {
        VK_PIPELINE_STAGE_ACCELERATION_STRUCTURE_BUILD_BIT_KHR,
        VK_ACCESS_ACCELERATION_STRUCTURE_READ_BIT_KHR,
        VK_ACCESS_ACCELERATION_STRUCTURE_WRITE_BIT_KHR
    };
    m_context->GetRayTracingFunctions().cmd_copy_acceleration_structure(
        vulkan_commands.BeginCommand(access), &copy
    );
}

void VulkanRayTracing::RecordBuilds(
    VulkanCommandList& commands,
    const std::vector<PendingBuild>& builds
) const
{
    if (builds.empty())
        return;

    std::vector<VkAccelerationStructureBuildGeometryInfoKHR> infos;
    std::vector<std::vector<VkAccelerationStructureBuildRangeInfoKHR>> ranges;
    for (const PendingBuild& build : builds)
    {
        infos.push_back(build.target.DescribeBuild(build.geometries, build.scratch, build.mode));
        ranges.push_back(build.target.DescribeRanges());
    }

    std::vector<const VkAccelerationStructureBuildRangeInfoKHR*> range_pointers;
    for (const std::vector<VkAccelerationStructureBuildRangeInfoKHR>& build_ranges : ranges)
        range_pointers.push_back(build_ranges.data());

    const VulkanCommandAccess access = {
        VK_PIPELINE_STAGE_ACCELERATION_STRUCTURE_BUILD_BIT_KHR,
        VK_ACCESS_ACCELERATION_STRUCTURE_READ_BIT_KHR | VK_ACCESS_SHADER_READ_BIT,
        VK_ACCESS_ACCELERATION_STRUCTURE_WRITE_BIT_KHR
    };
    m_context->GetRayTracingFunctions().cmd_build_acceleration_structures(
        commands.BeginCommand(access),
        static_cast<uint32_t>(infos.size()),
        infos.data(),
        range_pointers.data()
    );
}

}  // namespace chrono_compute

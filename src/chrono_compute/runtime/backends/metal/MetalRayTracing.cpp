// SPDX-License-Identifier: BSD-3-Clause

#include "chrono_compute/runtime/backends/metal/MetalRayTracing.h"

#include <utility>

#include "InstanceDescriptors_kernels.h"
#include "chrono_compute/runtime/backends/metal/MetalAccelerationStructure.h"
#include "chrono_compute/runtime/backends/metal/MetalCommandList.h"

namespace chrono_compute {

namespace {

const MetalAccelerationStructure& ToMetal(const IAccelerationStructure& structure)
{
    return static_cast<const MetalAccelerationStructure&>(structure);
}

MetalCommandList& OpenForRayTracing(ICommandList& commands)
{
    commands.RequireUngated("Acceleration structure commands");
    commands.RequireKernelQueue("Acceleration structure commands");
    return static_cast<MetalCommandList&>(commands);
}

void AddBuilds(MetalCommandList& commands, MetalStructureBuilds step)
{
    if (!step.builds.empty())
        commands.Add(std::move(step));
}

}  // namespace

MetalRayTracing::MetalRayTracing(std::shared_ptr<const MetalContext> context)
    : m_context(std::move(context)),
      m_descriptor_kernel(m_context, metal::WriteInstanceDescriptors.code)
{
}

std::unique_ptr<IAccelerationStructure> MetalRayTracing::CreateAccelerationStructure(
    const TriangleMeshDesc& desc
)
{
    return MetalAccelerationStructure::Create(m_context, {desc.geometries, desc.options});
}

std::unique_ptr<IAccelerationStructure> MetalRayTracing::CreateAccelerationStructure(
    const BoxSetDesc& desc
)
{
    return MetalAccelerationStructure::Create(m_context, {desc.geometries, desc.options});
}

std::unique_ptr<IAccelerationStructure> MetalRayTracing::CreateAccelerationStructure(
    const InstanceListDesc& desc
)
{
    return MetalAccelerationStructure::Create(
        m_context, {InstanceCount{desc.instance_count}, desc.options}
    );
}

std::unique_ptr<IAccelerationStructure> MetalRayTracing::CreateAccelerationStructureCopy(
    const IAccelerationStructure& source,
    AccelerationStructureCopyMode mode
)
{
    return MetalAccelerationStructure::CreateCopy(ToMetal(source), mode);
}

void MetalRayTracing::BuildAccelerationStructures(
    ICommandList& commands,
    const std::vector<TriangleBuild>& builds
)
{
    MetalCommandList& list = OpenForRayTracing(commands);

    MetalStructureBuilds step;
    for (const TriangleBuild& build : builds)
    {
        const MetalAccelerationStructure& target = ToMetal(build.target);
        step.builds.push_back(target.DescribeBuild(
            target.DescribeTriangles(build.geometries), build.scratch, build.mode
        ));
    }
    AddBuilds(list, std::move(step));
}

void MetalRayTracing::BuildAccelerationStructures(
    ICommandList& commands,
    const std::vector<BoxBuild>& builds
)
{
    MetalCommandList& list = OpenForRayTracing(commands);

    MetalStructureBuilds step;
    for (const BoxBuild& build : builds)
    {
        const MetalAccelerationStructure& target = ToMetal(build.target);
        step.builds.push_back(
            target.DescribeBuild(target.DescribeBoxes(build.geometries), build.scratch, build.mode)
        );
    }
    AddBuilds(list, std::move(step));
}

void MetalRayTracing::BuildAccelerationStructures(
    ICommandList& commands,
    const std::vector<InstanceBuild>& builds
)
{
    MetalCommandList& list = OpenForRayTracing(commands);
    const MetalKernel& kernel = m_descriptor_kernel.Get();
    const auto instances_per_group = static_cast<uint32_t>(kernel.GetBlockShape().width);

    MetalStructureBuilds step;
    for (const InstanceBuild& build : builds)
    {
        const MetalAccelerationStructure& target = ToMetal(build.target);
        const uint32_t count = target.CountInstances(build.instances);
        step.builds.push_back(
            target.DescribeBuild(target.DescribeInstances(), build.scratch, build.mode)
        );
        if (count == 0)
            continue;

        const metal::WriteInstanceDescriptorsParameters parameters = {
            {build.instances.GetDeviceAddress()}, {target.LocateInstanceDescriptors()}, count
        };
        const uint32_t group_count = (count + instances_per_group - 1) / instances_per_group;
        step.preparations.push_back(
            list.PrepareLaunch({kernel, &parameters, sizeof(parameters), {group_count, 1, 1}})
        );
    }
    AddBuilds(list, std::move(step));
}

void MetalRayTracing::WriteCompactedSize(
    ICommandList& commands,
    const IAccelerationStructure& structure
)
{
    OpenForRayTracing(commands).Add(ToMetal(structure).DescribeCompactedSizeWrite());
}

void MetalRayTracing::CopyAccelerationStructure(
    ICommandList& commands,
    const IAccelerationStructure& source,
    IAccelerationStructure& target,
    AccelerationStructureCopyMode mode
)
{
    OpenForRayTracing(commands).Add(ToMetal(target).DescribeCopy(ToMetal(source), mode));
}

}  // namespace chrono_compute

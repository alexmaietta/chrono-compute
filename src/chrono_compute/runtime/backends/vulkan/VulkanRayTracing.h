// SPDX-License-Identifier: BSD-3-Clause

#pragma once

#include <memory>
#include <vector>

#include "chrono_compute/runtime/backends/IRayTracing.h"
#include "chrono_compute/runtime/backends/vulkan/VulkanAccelerationStructure.h"
#include "chrono_compute/runtime/backends/vulkan/VulkanCommandList.h"
#include "chrono_compute/runtime/backends/vulkan/VulkanContext.h"

namespace chrono_compute {

class VulkanRayTracing : public IRayTracing {
  public:
    explicit VulkanRayTracing(std::shared_ptr<const VulkanContext> context);

    std::unique_ptr<IAccelerationStructure> CreateAccelerationStructure(
        const TriangleMeshDesc& desc
    ) override;
    std::unique_ptr<IAccelerationStructure> CreateAccelerationStructure(
        const BoxSetDesc& desc
    ) override;
    std::unique_ptr<IAccelerationStructure> CreateAccelerationStructure(
        const InstanceListDesc& desc
    ) override;
    std::unique_ptr<IAccelerationStructure> CreateAccelerationStructureCopy(
        const IAccelerationStructure& source,
        AccelerationStructureCopyMode mode
    ) override;

    void BuildAccelerationStructures(
        ICommandList& commands,
        const std::vector<TriangleBuild>& builds
    ) override;
    void BuildAccelerationStructures(
        ICommandList& commands,
        const std::vector<BoxBuild>& builds
    ) override;
    void BuildAccelerationStructures(
        ICommandList& commands,
        const std::vector<InstanceBuild>& builds
    ) override;
    void WriteCompactedSize(
        ICommandList& commands,
        const IAccelerationStructure& structure
    ) override;
    void CopyAccelerationStructure(
        ICommandList& commands,
        const IAccelerationStructure& source,
        IAccelerationStructure& target,
        AccelerationStructureCopyMode mode
    ) override;

  private:
    struct PendingBuild {
        const VulkanAccelerationStructure& target;
        VulkanAccelerationStructure::Geometries geometries;
        BufferRange scratch;
        AccelerationStructureBuildMode mode;
    };

    void RecordBuilds(VulkanCommandList& commands, const std::vector<PendingBuild>& builds) const;

    std::shared_ptr<const VulkanContext> m_context;
};

}  // namespace chrono_compute

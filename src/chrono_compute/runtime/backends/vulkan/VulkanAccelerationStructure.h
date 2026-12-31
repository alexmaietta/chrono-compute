// SPDX-License-Identifier: BSD-3-Clause

#pragma once

#include <cstddef>
#include <cstdint>
#include <memory>
#include <optional>
#include <vector>

#include "chrono_compute/runtime/backends/AccelerationStructureShape.h"
#include "chrono_compute/runtime/backends/IRayTracing.h"
#include "chrono_compute/runtime/backends/vulkan/VulkanBuffer.h"
#include "chrono_compute/runtime/backends/vulkan/VulkanContext.h"
#include "chrono_compute/runtime/backends/vulkan/VulkanHandle.h"

namespace chrono_compute {

class VulkanAccelerationStructure : public IAccelerationStructure {
  public:
    using Geometries = std::vector<VkAccelerationStructureGeometryKHR>;

    struct Shape {
        AccelerationStructureShape contents;
        VkAccelerationStructureTypeKHR type;
        VkBuildAccelerationStructureFlagsKHR flags;
        Geometries geometries = {};
        std::vector<uint32_t> primitive_counts = {};
    };

    static std::unique_ptr<VulkanAccelerationStructure> CreateTriangles(
        std::shared_ptr<const VulkanContext> context,
        const TriangleMeshDesc& desc
    );
    static std::unique_ptr<VulkanAccelerationStructure> CreateBoxes(
        std::shared_ptr<const VulkanContext> context,
        const BoxSetDesc& desc
    );
    static std::unique_ptr<VulkanAccelerationStructure> CreateInstances(
        std::shared_ptr<const VulkanContext> context,
        const InstanceListDesc& desc
    );
    static std::unique_ptr<VulkanAccelerationStructure> CreateCopy(
        const VulkanAccelerationStructure& source,
        AccelerationStructureCopyMode mode
    );

    uint64_t GetHandle() const override;
    size_t GetMemorySize() const override;
    size_t GetScratchSize(AccelerationStructureBuildMode mode) const override;
    size_t GetCompactedSize() const override;

    VkAccelerationStructureKHR GetStructure() const;
    VkQueryPool GetCompactedSizeQuery() const;

    Geometries DescribeTriangles(const std::vector<TriangleInput>& inputs) const;
    Geometries DescribeBoxes(const std::vector<BufferRange>& inputs) const;
    Geometries DescribeInstances(const BufferRange& instances) const;

    VkAccelerationStructureBuildGeometryInfoKHR DescribeBuild(
        const Geometries& geometries,
        const BufferRange& scratch,
        AccelerationStructureBuildMode mode
    ) const;
    std::vector<VkAccelerationStructureBuildRangeInfoKHR> DescribeRanges() const;
    VkCopyAccelerationStructureInfoKHR DescribeCopy(
        const VulkanAccelerationStructure& source,
        AccelerationStructureCopyMode mode
    ) const;

  private:
    static std::unique_ptr<VulkanAccelerationStructure> CreateForShape(
        std::shared_ptr<const VulkanContext> context,
        Shape shape
    );

    VulkanAccelerationStructure(
        std::shared_ptr<const VulkanContext> context,
        Shape shape,
        const VkAccelerationStructureBuildSizesInfoKHR& sizes,
        VkDeviceSize storage_size
    );

    std::shared_ptr<const VulkanContext> m_context;

    Shape m_shape;
    VkAccelerationStructureBuildSizesInfoKHR m_sizes;

    VulkanBuffer m_storage;
    VulkanHandle<VkAccelerationStructureKHR> m_structure;
    VkDeviceAddress m_address;
    std::optional<VulkanHandle<VkQueryPool>> m_compacted_size_query;
};

}  // namespace chrono_compute

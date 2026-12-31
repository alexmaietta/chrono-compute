// SPDX-License-Identifier: BSD-3-Clause

#pragma once

#include <cstddef>
#include <cstdint>
#include <memory>
#include <optional>
#include <vector>

#include "chrono_compute/runtime/backends/AccelerationStructureShape.h"
#include "chrono_compute/runtime/backends/IRayTracing.h"
#include "chrono_compute/runtime/backends/metal/MetalBuffer.h"
#include "chrono_compute/runtime/backends/metal/MetalContext.h"
#include "chrono_compute/runtime/backends/metal/MetalSteps.h"

namespace chrono_compute {

class MetalAccelerationStructure : public IAccelerationStructure {
  public:
    using Inputs = NS::SharedPtr<MTL4::AccelerationStructureDescriptor>;

    static std::unique_ptr<MetalAccelerationStructure> Create(
        std::shared_ptr<const MetalContext> context,
        const AccelerationStructureShape& shape
    );
    static std::unique_ptr<MetalAccelerationStructure> CreateCopy(
        const MetalAccelerationStructure& source,
        AccelerationStructureCopyMode mode
    );
    ~MetalAccelerationStructure() override;

    MetalAccelerationStructure(const MetalAccelerationStructure&) = delete;
    MetalAccelerationStructure& operator=(const MetalAccelerationStructure&) = delete;

    uint64_t GetHandle() const override;
    size_t GetMemorySize() const override;
    size_t GetScratchSize(AccelerationStructureBuildMode mode) const override;
    size_t GetCompactedSize() const override;

    const MTL::AccelerationStructure& GetStructure() const;
    uint64_t LocateInstanceDescriptors() const;
    uint32_t CountInstances(const BufferRange& instances) const;

    Inputs DescribeTriangles(const std::vector<TriangleInput>& inputs) const;
    Inputs DescribeBoxes(const std::vector<BufferRange>& boxes) const;
    Inputs DescribeInstances() const;

    MetalStructureBuild DescribeBuild(
        Inputs inputs,
        const BufferRange& scratch,
        AccelerationStructureBuildMode mode
    ) const;
    MetalStructureCopy DescribeCopy(
        const MetalAccelerationStructure& source,
        AccelerationStructureCopyMode mode
    ) const;
    MetalCompactedSizeWrite DescribeCompactedSizeWrite() const;

  private:
    MetalAccelerationStructure(
        std::shared_ptr<const MetalContext> context,
        const AccelerationStructureShape& shape,
        const MTL::AccelerationStructureSizes& sizes,
        size_t storage_size
    );

    const MetalBuffer& RequireCompactedSize() const;

    std::shared_ptr<const MetalContext> m_context;
    AccelerationStructureShape m_shape;
    MTL::AccelerationStructureSizes m_sizes;
    NS::SharedPtr<MTL::AccelerationStructure> m_structure;
    MetalBuffer m_entry;
    std::optional<MetalBuffer> m_instance_descriptors;
    std::optional<MetalBuffer> m_compacted_size;
};

}  // namespace chrono_compute

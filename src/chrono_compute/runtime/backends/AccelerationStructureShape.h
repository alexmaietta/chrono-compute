// SPDX-License-Identifier: BSD-3-Clause

#pragma once

#include <cstddef>
#include <cstdint>
#include <variant>
#include <vector>

#include "chrono_compute/runtime/backends/IRayTracing.h"

namespace chrono_compute {

struct InstanceCount {
    uint32_t value;
};

class AccelerationStructureShape {
  public:
    using Contents = std::
        variant<std::vector<TriangleGeometryDesc>, std::vector<BoxGeometryDesc>, InstanceCount>;

    AccelerationStructureShape(Contents contents, const AccelerationStructureBuildOptions& options);

    const Contents& GetContents() const;
    const AccelerationStructureBuildOptions& GetOptions() const;

    const std::vector<TriangleGeometryDesc>& RequireMatchingInputs(
        const std::vector<TriangleInput>& inputs
    ) const;
    const std::vector<BoxGeometryDesc>& RequireMatchingInputs(
        const std::vector<BufferRange>& boxes
    ) const;
    InstanceCount RequireMatchingInputs(const BufferRange& instances) const;

    void RequireBuildable(
        const IAccelerationStructure& target,
        size_t built_size,
        const BufferRange& scratch,
        AccelerationStructureBuildMode mode
    ) const;

  private:
    template <typename Geometry>
    const std::vector<Geometry>& RequireGeometries(size_t input_count) const;

    Contents m_contents;
    AccelerationStructureBuildOptions m_options;
};

}  // namespace chrono_compute

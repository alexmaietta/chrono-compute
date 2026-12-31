// SPDX-License-Identifier: BSD-3-Clause

#pragma once

#include <array>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <optional>
#include <vector>

#include "chrono_compute/runtime/array/Array.h"
#include "chrono_compute/runtime/device/Stream.h"
#include "chrono_compute/runtime/graphics/BottomLevelAccelerationStructure.h"
#include "chrono_compute/runtime/types/Transform.h"
#include "chrono_compute/runtime/types/Vector.h"

namespace chrono_compute::graphics {

enum class InstanceFlags : uint8_t {
    None = 0,
    DisableCulling = 1,
    FlipFacing = 2,
    ForceOpaque = 4,
    ForceNonOpaque = 8,
};

struct InstanceInputs {
    Array<Transform, 2> poses;
    Array<int32_t, 2> bottom_levels;
    Array<uint8_t, 2> masks;
    std::optional<Array<int32_t, 2>> custom_indices = std::nullopt;
    std::optional<Array<uint8_t, 2>> flags = std::nullopt;
    std::optional<Array<Vec3, 2>> scales = std::nullopt;
};

class InstanceState;

class InstanceAccelerationStructure {
  public:
    using Shape = std::array<int32_t, 2>;

    InstanceAccelerationStructure(
        std::vector<BottomLevelAccelerationStructure> bottom_levels,
        const Shape& shape,
        const AccelerationStructureOptions& options,
        const Stream& stream
    );

    Shape GetShape() const;
    uint64_t GetId(int32_t structure) const;
    Array<uint64_t> GetIds() const;
    size_t GetMemorySize() const;

    void ReplaceBottomLevel(
        int32_t index,
        BottomLevelAccelerationStructure bottom_level,
        const Stream& stream
    );
    void Rebuild(const InstanceInputs& inputs, const Stream& stream) const;
    void RebuildStructures(
        const InstanceInputs& inputs,
        const std::vector<int32_t>& structures,
        const Stream& stream
    ) const;
    void Refit(const InstanceInputs& inputs, const Stream& stream) const;
    void RefitStructures(
        const InstanceInputs& inputs,
        const std::vector<int32_t>& structures,
        const Stream& stream
    ) const;
    void Refit(const Array<Transform, 2>& poses, const Stream& stream) const;
    void Refit(
        const Array<Transform, 2>& poses,
        const Array<Vec3, 2>& scales,
        const Stream& stream
    ) const;

  private:
    std::shared_ptr<InstanceState> m_state;
};

}  // namespace chrono_compute::graphics

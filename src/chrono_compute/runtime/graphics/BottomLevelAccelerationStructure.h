// SPDX-License-Identifier: BSD-3-Clause

#pragma once

#include <cstddef>
#include <cstdint>
#include <memory>
#include <optional>
#include <vector>

#include "chrono_compute/runtime/array/AnyArray.h"
#include "chrono_compute/runtime/array/Array.h"
#include "chrono_compute/runtime/device/Stream.h"
#include "chrono_compute/runtime/types/Vector.h"

namespace chrono_compute::graphics {

enum class BuildPreference { FastTrace, FastBuild };

struct AccelerationStructureOptions {
    BuildPreference preference = BuildPreference::FastTrace;
    bool allow_update = false;
};

struct BottomLevelOptions {
    AccelerationStructureOptions build = {};
    bool compact = false;
};

struct TriangleGeometry {
    Array<Vec3> points;
    std::optional<AnyArray> indices = std::nullopt;
    bool is_opaque = true;
};

struct BoxGeometry {
    Array<Vec3> lowers;
    Array<Vec3> uppers;
    bool is_opaque = true;
};

class BottomLevelState;
class BottomLevelBatch;

class BottomLevelAccelerationStructure {
  public:
    BottomLevelAccelerationStructure(
        const std::vector<TriangleGeometry>& geometries,
        const BottomLevelOptions& options,
        const Stream& stream
    );
    BottomLevelAccelerationStructure(
        const std::vector<BoxGeometry>& geometries,
        const BottomLevelOptions& options,
        const Stream& stream
    );

    const Device& GetDevice() const;
    uint64_t GetId() const;
    size_t GetMemorySize() const;

    BottomLevelAccelerationStructure Clone(const Stream& stream) const;

    void Rebuild(const std::vector<TriangleGeometry>& geometries, const Stream& stream) const;
    void Rebuild(const std::vector<BoxGeometry>& geometries, const Stream& stream) const;
    void Refit(const std::vector<TriangleGeometry>& geometries, const Stream& stream) const;
    void Refit(const std::vector<BoxGeometry>& geometries, const Stream& stream) const;

  private:
    friend class BottomLevelBatch;

    explicit BottomLevelAccelerationStructure(std::shared_ptr<const BottomLevelState> state);

    std::shared_ptr<const BottomLevelState> m_state;
};

std::vector<BottomLevelAccelerationStructure> BuildBottomLevels(
    const std::vector<std::vector<TriangleGeometry>>& geometry_lists,
    const BottomLevelOptions& options,
    const Stream& stream
);
std::vector<BottomLevelAccelerationStructure> BuildBottomLevels(
    const std::vector<std::vector<BoxGeometry>>& geometry_lists,
    const BottomLevelOptions& options,
    const Stream& stream
);

void RebuildBottomLevels(
    const std::vector<BottomLevelAccelerationStructure>& bottom_levels,
    const std::vector<std::vector<TriangleGeometry>>& geometry_lists,
    const Stream& stream
);
void RebuildBottomLevels(
    const std::vector<BottomLevelAccelerationStructure>& bottom_levels,
    const std::vector<std::vector<BoxGeometry>>& geometry_lists,
    const Stream& stream
);

void RefitBottomLevels(
    const std::vector<BottomLevelAccelerationStructure>& bottom_levels,
    const std::vector<std::vector<TriangleGeometry>>& geometry_lists,
    const Stream& stream
);
void RefitBottomLevels(
    const std::vector<BottomLevelAccelerationStructure>& bottom_levels,
    const std::vector<std::vector<BoxGeometry>>& geometry_lists,
    const Stream& stream
);

}  // namespace chrono_compute::graphics

// SPDX-License-Identifier: BSD-3-Clause

#pragma once

#include <cstdint>
#include <memory>
#include <optional>

#include "chrono_compute/runtime/array/Array.h"
#include "chrono_compute/runtime/module/SpatialStructure.h"
#include "chrono_compute/runtime/types/Vector.h"
#include "chrono_compute/runtime/utils/ItemCount.h"
#include "chrono_compute/spatial/hash_grid/HashGridData.h"

namespace chrono_compute {

class ScopedMemoryLabel;

class HashGrid {
  public:
    HashGrid(const Vec3i& dims, const Stream& stream);

    uint64_t GetId() const;
    operator DevicePointer<HashGridData>() const;
    const Device& GetDevice() const;
    uint64_t GetRevision() const;
    StructureContents ListContents() const;

    void Reserve(int32_t point_count);
    void Build(
        const Array<Vec3>& points,
        float radius,
        const Stream& stream,
        const std::optional<Array<int32_t>>& groups = std::nullopt,
        const std::optional<utils::ItemCount>& point_count = std::nullopt
    );

  private:
    struct State;

    HashGrid(const ScopedMemoryLabel& label, const Vec3i& dims, const Stream& stream);

    int32_t CountReservedPoints() const;
    Array<int32_t> ViewPointCount() const;
    HashGridData DescribeData(int32_t point_count, float radius, bool has_groups) const;

    std::shared_ptr<State> m_state;
};

}  // namespace chrono_compute

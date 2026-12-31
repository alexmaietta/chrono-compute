// SPDX-License-Identifier: BSD-3-Clause

#pragma once

#include <cstdint>
#include <memory>
#include <optional>

#include "chrono_compute/runtime/array/Array.h"
#include "chrono_compute/runtime/module/SpatialStructure.h"
#include "chrono_compute/runtime/types/Scalar.h"
#include "chrono_compute/runtime/types/Vector.h"
#include "chrono_compute/spatial/bvh/BvhData.h"

namespace chrono_compute {

class ScopedMemoryLabel;
struct MeshState;

enum class BvhConstructor {
    Sah,
    Median,
    Lbvh,
};

struct BvhOptions {
    BvhConstructor constructor = BvhConstructor::Lbvh;
    std::optional<Array<int32_t>> groups = std::nullopt;
    int32_t leaf_size = 1;
    std::optional<int32_t> group_count = std::nullopt;
    bool track_growth = false;
};

struct BvhGrowthBuffers {
    Array<float> area_sums;
    Array<Vec2> built_areas;
};

class Bvh {
  public:
    Bvh(Array<Vec3> lowers, Array<Vec3> uppers, const Stream& stream, BvhOptions options = {});

    uint64_t GetId() const;
    operator DevicePointer<BvhData>() const;
    const Device& GetDevice() const;
    const Array<Vec3>& GetLowers() const;
    const Array<Vec3>& GetUppers() const;
    const std::optional<Array<int32_t>>& GetGroups() const;
    std::optional<int32_t> GetGroupCount() const;
    const std::optional<Array<int32_t>>& GetGroupRoots() const;
    bool TracksGrowth() const;
    BvhConstructor GetConstructor() const;
    uint64_t GetRevision() const;
    StructureContents ListContents() const;

    void Refit(const Stream& stream);
    void Rebuild(
        const Stream& stream,
        const std::optional<BvhConstructor>& constructor = std::nullopt
    );
    void RefitGroups(const Array<Bool>& mask, const Stream& stream);
    void RebuildGroups(const Array<Bool>& mask, const Stream& stream);
    void MeasureGrowth(const Array<float>& growth, const Stream& stream) const;

  private:
    struct State;
    friend struct MeshState;

    Bvh(const ScopedMemoryLabel& label,
        Array<Vec3> lowers,
        Array<Vec3> uppers,
        const Stream& stream,
        BvhOptions options);

    BvhData DescribeData() const;
    void ReleaseRefitData(const Stream& stream);
    void LinkOnDevice(const Stream& stream);
    void ReserveSortBuffers();
    void LinkOnHost(BvhConstructor constructor, const Stream& stream);
    void ReserveGroupBuffers(bool track_growth);
    void FindGroupRoots(const Stream& stream);
    void StoreGrowthBaseline(const Stream& stream);
    void RequireGroupMask(const Array<Bool>& mask, const Stream& stream) const;
    void LinkGroupsOnDevice(const Array<Bool>& mask, const Stream& stream);
    Array<uint32_t> MarkGroups(const Array<Bool>& mask, const Stream& stream) const;
    void StoreGrowthBaseline(const Array<Bool>& mask, const Stream& stream);

    std::shared_ptr<State> m_state;
};

}  // namespace chrono_compute

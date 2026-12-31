// SPDX-License-Identifier: BSD-3-Clause

#pragma once

#include <cstdint>
#include <memory>

#include "chrono_compute/runtime/array/Array.h"
#include "chrono_compute/runtime/module/SpatialStructure.h"
#include "chrono_compute/runtime/types/Vector.h"
#include "chrono_compute/spatial/heightfield/HeightfieldData.h"

namespace chrono_compute {

enum class HeightfieldCasting { March, Triangles };

struct HeightfieldOptions {
    int32_t border = 0;
    HeightfieldCasting hardware_casting = HeightfieldCasting::March;
};

struct HeightfieldState;

class Heightfield {
  public:
    Heightfield(
        Array<float, 3> heights,
        const Vec2& spacing,
        const Stream& stream,
        const HeightfieldOptions& options = {}
    );

    uint64_t GetId() const;
    operator DevicePointer<HeightfieldData>() const;
    const Device& GetDevice() const;
    const Array<float, 3>& GetHeights() const;
    const Vec2& GetSpacing() const;
    int32_t GetBorder() const;
    HeightfieldCasting GetHardwareCasting() const;
    uint64_t GetRevision() const;
    StructureContents ListContents() const;
    uint64_t GetGridRevision(int32_t grid) const;

    void SetHeights(Array<float, 3> heights, const Stream& stream);
    void SetRegion(
        const HeightfieldRegion& region,
        const Array<float, 2>& heights,
        const Stream& stream
    );
    void Refit(const Stream& stream);
    void Refit(const Array<int32_t>& grids, const Stream& stream);
    void RefitRegion(const HeightfieldRegion& region, const Stream& stream);
    void RefitRegions(
        const Array<HeightfieldRegion>& regions,
        int32_t most_rows,
        int32_t most_columns,
        const Stream& stream
    );

  private:
    std::shared_ptr<HeightfieldState> m_state;
};

}  // namespace chrono_compute

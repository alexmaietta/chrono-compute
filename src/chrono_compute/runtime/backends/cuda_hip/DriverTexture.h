// SPDX-License-Identifier: BSD-3-Clause

#pragma once

#include <cstdint>
#include <memory>

#include "chrono_compute/runtime/backends/ITexture.h"
#include "chrono_compute/runtime/backends/cuda_hip/DriverContext.h"

namespace chrono_compute {

class DriverTexture : public ITexture {
  public:
    DriverTexture(std::shared_ptr<const DriverContext> context, const TextureDesc& desc);

    const TextureDesc& GetDesc() const override;
    bool CanFilterLinearly() const override;

    DriverResourceDesc DescribeLevels() const;
    DriverResourceDesc DescribeLevel(uint32_t level) const;

    DriverBoxCopy DescribeWrite(uint64_t source, const TextureRegion& region) const;
    DriverBoxCopy DescribeRead(uint64_t target, const TextureRegion& region) const;
    DriverBoxCopy DescribeLevelCopy(const DriverTexture& source, uint32_t level) const;

  private:
    DriverBoxCopy DescribeRegionBox(const TextureRegion& region) const;
    DriverCopyEnd LocateTexels(const TextureRegion& region) const;
    void* FindLevel(uint32_t level) const;

    std::shared_ptr<const DriverContext> m_context;
    TextureDesc m_desc;
    std::shared_ptr<void> m_levels;
};

}  // namespace chrono_compute

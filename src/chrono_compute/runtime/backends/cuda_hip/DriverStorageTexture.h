// SPDX-License-Identifier: BSD-3-Clause

#pragma once

#include <cstdint>
#include <memory>
#include <vector>

#include "chrono_compute/runtime/backends/IStorageTexture.h"
#include "chrono_compute/runtime/backends/cuda_hip/DriverBuffer.h"
#include "chrono_compute/runtime/backends/cuda_hip/DriverTexture.h"

namespace chrono_compute {

class DriverStorageTexture : public IStorageTexture {
  public:
    DriverStorageTexture(
        std::shared_ptr<const DriverContext> context,
        const DriverTexture& texture
    );

    uint64_t GetFirstLevelHandle() const override;

  private:
    std::shared_ptr<const DriverContext> m_context;
    std::vector<std::shared_ptr<void>> m_surfaces;
    DriverBuffer m_handles;
};

}  // namespace chrono_compute

// SPDX-License-Identifier: BSD-3-Clause

#pragma once

#include <cstdint>
#include <memory>

#include "chrono_compute/runtime/backends/ISampledTexture.h"
#include "chrono_compute/runtime/backends/cuda_hip/DriverTexture.h"

namespace chrono_compute {

class DriverSampledTexture : public ISampledTexture {
  public:
    DriverSampledTexture(
        std::shared_ptr<const DriverContext> context,
        const DriverTexture& texture,
        const SamplerDesc& desc
    );
    ~DriverSampledTexture() override;

    DriverSampledTexture(const DriverSampledTexture&) = delete;
    DriverSampledTexture& operator=(const DriverSampledTexture&) = delete;

    const SamplerDesc& GetSamplerDesc() const override;
    uint64_t GetHandle() const override;

  private:
    std::shared_ptr<const DriverContext> m_context;
    SamplerDesc m_desc;
    uint64_t m_handle = 0;
};

}  // namespace chrono_compute

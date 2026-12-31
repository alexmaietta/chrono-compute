// SPDX-License-Identifier: BSD-3-Clause

#pragma once

#include <cstdint>

#include "chrono_compute/runtime/backends/IStorageTexture.h"
#include "chrono_compute/runtime/backends/ITexture.h"
#include "chrono_compute/runtime/backends/vulkan/VulkanContext.h"
#include "chrono_compute/runtime/backends/vulkan/VulkanHandle.h"

namespace chrono_compute {

class VulkanStorageTexture : public IStorageTexture {
  public:
    VulkanStorageTexture(const VulkanContext& context, const ITexture& texture);

    uint64_t GetFirstLevelHandle() const override;

  private:
    VulkanHandle<uint32_t> m_descriptors;
};

}  // namespace chrono_compute

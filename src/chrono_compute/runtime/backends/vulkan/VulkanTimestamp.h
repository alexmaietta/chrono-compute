// SPDX-License-Identifier: BSD-3-Clause

#pragma once

#include <cstdint>
#include <memory>

#include "chrono_compute/runtime/backends/ITimestamp.h"
#include "chrono_compute/runtime/backends/vulkan/VulkanContext.h"
#include "chrono_compute/runtime/backends/vulkan/VulkanHandle.h"

namespace chrono_compute {

class VulkanTimestamp : public ITimestamp {
  public:
    explicit VulkanTimestamp(std::shared_ptr<const VulkanContext> context);

    uint64_t ReadNanoseconds() const override;

    VkQueryPool GetPool() const;
    void MarkSubmitted();

  private:
    std::shared_ptr<const VulkanContext> m_context;
    double m_period;
    VulkanHandle<VkQueryPool> m_pool;
    bool m_is_submitted = false;
};

}  // namespace chrono_compute

// SPDX-License-Identifier: BSD-3-Clause

#pragma once

#include <cstdint>
#include <memory>
#include <mutex>
#include <optional>

#include "chrono_compute/runtime/backends/IFence.h"
#include "chrono_compute/runtime/backends/vulkan/VulkanContext.h"
#include "chrono_compute/runtime/backends/vulkan/VulkanHandle.h"

namespace chrono_compute {

class VulkanFence : public IFence {
  public:
    explicit VulkanFence(std::shared_ptr<const VulkanContext> context);

    uint64_t GetCompletedValue() const override;
    bool WaitFor(uint64_t value, std::chrono::nanoseconds timeout) const override;
    void Signal(uint64_t value) override;

    SharedHandle Share() const override;

    VkSemaphore GetHandle() const;

  private:
    std::shared_ptr<const VulkanContext> m_context;
    VulkanHandle<VkSemaphore> m_timeline;
    mutable std::mutex m_shared_mutex;
    mutable std::optional<SharedHandle> m_shared;
};

}  // namespace chrono_compute

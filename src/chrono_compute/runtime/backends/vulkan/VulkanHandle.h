// SPDX-License-Identifier: BSD-3-Clause

#pragma once

#include <functional>
#include <utility>

#include <volk.h>

namespace chrono_compute {

template <typename Handle>
class VulkanHandle {
  public:
    using Destroy = std::function<void(Handle)>;
    using DestroyOnDevice = void(VKAPI_PTR*)(VkDevice, Handle, const VkAllocationCallbacks*);

    VulkanHandle(Handle handle, Destroy destroy)
        : m_handle(handle),
          m_destroy(std::move(destroy))
    {
    }

    VulkanHandle(VkDevice device, Handle handle, DestroyOnDevice destroy)
        : VulkanHandle(handle, [device, destroy](Handle owned) { destroy(device, owned, nullptr); })
    {
    }

    VulkanHandle(VulkanHandle&& other) noexcept
        : m_handle(other.m_handle),
          m_destroy(std::exchange(other.m_destroy, nullptr))
    {
    }

    ~VulkanHandle()
    {
        if (m_destroy)
            m_destroy(m_handle);
    }

    VulkanHandle(const VulkanHandle&) = delete;
    VulkanHandle& operator=(const VulkanHandle&) = delete;

    void Abandon() noexcept
    {
        m_destroy = nullptr;
    }

    Handle Get() const
    {
        return m_handle;
    }

  private:
    Handle m_handle;
    Destroy m_destroy;
};

}  // namespace chrono_compute

// SPDX-License-Identifier: BSD-3-Clause

#pragma once

#include <cstddef>
#include <cstdint>
#include <deque>
#include <functional>
#include <memory>
#include <optional>
#include <vector>

#include "chrono_compute/runtime/backends/ISwapchain.h"
#include "chrono_compute/runtime/backends/vulkan/VulkanCommandList.h"
#include "chrono_compute/runtime/backends/vulkan/VulkanContext.h"
#include "chrono_compute/runtime/backends/vulkan/VulkanFence.h"
#include "chrono_compute/runtime/backends/vulkan/VulkanHandle.h"
#include "chrono_compute/runtime/backends/vulkan/VulkanQueue.h"
#include "chrono_compute/runtime/backends/vulkan/VulkanTexture.h"

namespace chrono_compute {

struct VulkanSwapchainImages {
    VulkanSwapchainImages(VkDevice device, VkSwapchainKHR swapchain, VkExtent2D image_extent);

    VulkanHandle<VkSwapchainKHR> handle;
    VkExtent2D extent;
    std::vector<VkImage> images;
    std::deque<VulkanHandle<VkSemaphore>> ready_to_present;
};

struct PresentMark {
    std::reference_wrapper<const IFence> fence;
    uint64_t value;
};

struct VulkanAcquireSlot {
    explicit VulkanAcquireSlot(VkDevice device);

    VulkanHandle<VkSemaphore> acquired;
    std::optional<PresentMark> consumed;
};

class VulkanSwapchain : public ISwapchain {
  public:
    VulkanSwapchain(std::shared_ptr<const VulkanContext> context, const SwapchainDesc& desc);
    ~VulkanSwapchain() override;
    VulkanSwapchain(const VulkanSwapchain&) = delete;
    VulkanSwapchain& operator=(const VulkanSwapchain&) = delete;

    uint32_t GetWidth() const override;
    uint32_t GetHeight() const override;

    display::ColorSpace GetColorSpace() const override;
    std::vector<display::ColorSpace> ListColorSpaces() const override;

    void Resize(uint32_t width, uint32_t height) override;
    void SetColorSpace(display::ColorSpace color_space) override;
    void Acquire(IQueue& queue) override;
    void Record(ICommandList& commands, const PresentSource& source) override;
    void Present(IQueue& queue, const IFence& fence, uint64_t value) override;

  private:
    struct AcquiredImage {
        uint32_t image;
        size_t slot;
    };

    void WaitForPresents();
    void Abandon() noexcept;
    void Rebuild();
    void AcquireImage();
    void SkipFrame();
    const VulkanTexture& StagePixels(VkCommandBuffer commands, const PresentPixels& pixels);
    void RecordBlit(VkCommandBuffer commands, const VulkanTexture& shown) const;

    std::shared_ptr<const VulkanContext> m_context;
    VulkanHandle<VkSurfaceKHR> m_surface;
    display::ColorSpace m_color_space = display::ColorSpace::Srgb;
    VkSurfaceFormatKHR m_format = {};
    VkPresentModeKHR m_present_mode = VK_PRESENT_MODE_FIFO_KHR;
    VkExtent2D m_requested_extent;

    std::optional<std::reference_wrapper<VulkanQueue>> m_queue;
    std::optional<VulkanSwapchainImages> m_images;
    std::deque<VulkanAcquireSlot> m_slots;
    size_t m_next_slot = 0;
    bool m_is_stale = true;
    bool m_is_skipping = false;
    std::optional<AcquiredImage> m_acquired;

    std::unique_ptr<VulkanTexture> m_staging;
    std::optional<PresentMark> m_last_present;
};

}  // namespace chrono_compute

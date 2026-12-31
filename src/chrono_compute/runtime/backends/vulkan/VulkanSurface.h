// SPDX-License-Identifier: BSD-3-Clause

#pragma once

#include <cstdint>
#include <vector>

#include "chrono_compute/runtime/backends/ISwapchain.h"
#include "chrono_compute/runtime/backends/vulkan/VulkanContext.h"
#include "chrono_compute/runtime/backends/vulkan/VulkanHandle.h"
#include "chrono_compute/runtime/backends/vulkan/VulkanInstance.h"

namespace chrono_compute {

VulkanHandle<VkSurfaceKHR> CreateVulkanSurface(
    const VulkanInstance& instance,
    const display::NativeSurface& native
);
std::vector<display::ColorSpace> ListSurfaceColorSpaces(
    VkPhysicalDevice device,
    VkSurfaceKHR surface
);
VkSurfaceFormatKHR ChooseSurfaceFormat(
    VkPhysicalDevice device,
    VkSurfaceKHR surface,
    display::ColorSpace color_space
);
VkPresentModeKHR ChoosePresentMode(
    VkPhysicalDevice device,
    VkSurfaceKHR surface,
    display::PresentMode requested
);
void RequirePresentSupport(const VulkanContext& context, VkSurfaceKHR surface);
VkExtent2D ChooseExtent(const VkSurfaceCapabilitiesKHR& capabilities, VkExtent2D requested);
uint32_t ChooseImageCount(const VkSurfaceCapabilitiesKHR& capabilities);
VkCompositeAlphaFlagBitsKHR ChooseCompositeAlpha(const VkSurfaceCapabilitiesKHR& capabilities);

}  // namespace chrono_compute

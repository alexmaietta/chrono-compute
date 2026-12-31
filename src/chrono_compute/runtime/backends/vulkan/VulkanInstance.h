// SPDX-License-Identifier: BSD-3-Clause

#pragma once

#include <functional>
#include <optional>
#include <vector>

#include "chrono_compute/runtime/backends/vulkan/VulkanCheck.h"
#include "chrono_compute/runtime/backends/vulkan/VulkanHandle.h"

namespace chrono_compute {

struct VulkanDebugFunctions {
    PFN_vkCmdBeginDebugUtilsLabelEXT cmd_begin_label;
    PFN_vkCmdEndDebugUtilsLabelEXT cmd_end_label;
    PFN_vkSetDebugUtilsObjectNameEXT set_object_name;
};

using VulkanInstanceCreator = std::function<VkInstance(const VkInstanceCreateInfo&)>;

VkInstance CreateInstanceHandle(const VkInstanceCreateInfo& info);

class VulkanInstance {
  public:
    explicit VulkanInstance(const VulkanInstanceCreator& create_instance = CreateInstanceHandle);

    VkInstance GetHandle() const;
    std::vector<VkPhysicalDevice> ListPhysicalDevices() const;
    bool HasExtension(const char* name) const;
    const std::optional<VulkanDebugFunctions>& GetDebugFunctions() const;

  private:
    std::vector<const char*> m_extensions;
    VulkanHandle<VkInstance> m_instance;
    std::optional<VulkanDebugFunctions> m_debug_functions;
    std::optional<VulkanHandle<VkDebugUtilsMessengerEXT>> m_messenger;
};

}  // namespace chrono_compute

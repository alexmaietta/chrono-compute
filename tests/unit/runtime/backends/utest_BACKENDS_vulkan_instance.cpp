// SPDX-License-Identifier: BSD-3-Clause

#include <string>
#include <vector>

#include <gtest/gtest.h>

#include "chrono_compute/runtime/backends/vulkan/VulkanBackend.h"
#include "chrono_compute/runtime/backends/vulkan/VulkanInstance.h"
#include "support/LogRecording.h"

using namespace chrono_compute;

TEST(BACKENDS_vulkan_instance, routes_driver_messages_to_the_logger)
{
    if (ListVulkanDevices().empty())
        GTEST_SKIP() << "Needs a Vulkan driver";
    const VulkanInstance instance;
    if (!instance.HasExtension(VK_EXT_DEBUG_UTILS_EXTENSION_NAME))
        GTEST_SKIP() << "Needs debug utils";
    ASSERT_EQ(volkInitialize(), VK_SUCCESS);
    const auto submit = reinterpret_cast<PFN_vkSubmitDebugUtilsMessageEXT>(
        vkGetInstanceProcAddr(instance.GetHandle(), "vkSubmitDebugUtilsMessageEXT")
    );
    const LogRecording recording;

    VkDebugUtilsMessengerCallbackDataEXT broken = {};
    broken.sType = VK_STRUCTURE_TYPE_DEBUG_UTILS_MESSENGER_CALLBACK_DATA_EXT;
    broken.pMessage = "broken";
    VkDebugUtilsMessengerCallbackDataEXT slow = broken;
    slow.pMessage = "slow";
    submit(
        instance.GetHandle(),
        VK_DEBUG_UTILS_MESSAGE_SEVERITY_ERROR_BIT_EXT,
        VK_DEBUG_UTILS_MESSAGE_TYPE_VALIDATION_BIT_EXT,
        &broken
    );
    submit(
        instance.GetHandle(),
        VK_DEBUG_UTILS_MESSAGE_SEVERITY_WARNING_BIT_EXT,
        VK_DEBUG_UTILS_MESSAGE_TYPE_PERFORMANCE_BIT_EXT,
        &slow
    );

    EXPECT_EQ(recording.GetMessages(), (std::vector<std::string>{"Vulkan broken", "Vulkan slow"}));
}

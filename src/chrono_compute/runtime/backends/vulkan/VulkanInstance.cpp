// SPDX-License-Identifier: BSD-3-Clause

#include "chrono_compute/runtime/backends/vulkan/VulkanInstance.h"

#include <algorithm>
#include <cstring>
#include <mutex>
#include <string>

#include "chrono_compute/runtime/backends/vulkan/VulkanPlatform.h"
#include "chrono_compute/runtime/core/Logger.h"

namespace chrono_compute {

namespace {

bool HasExtension(const std::vector<const char*>& extensions, const char* name)
{
    const auto is_named = [name](const char* extension) {
        return std::strcmp(extension, name) == 0;
    };
    return std::any_of(extensions.begin(), extensions.end(), is_named);
}

void RequireLoader()
{
    static const VkResult loaded = volkInitialize();
    if (loaded != VK_SUCCESS)
        throw DriverError("The Vulkan loader was not found");
}

void LoadFunctions(VkInstance instance)
{
    static std::once_flag loaded;
    std::call_once(loaded, volkLoadInstance, instance);
}

std::vector<VkExtensionProperties> ListAvailableExtensions()
{
    RequireLoader();

    uint32_t count = 0;
    Check(
        vkEnumerateInstanceExtensionProperties(nullptr, &count, nullptr),
        "Counting Vulkan instance extensions"
    );
    std::vector<VkExtensionProperties> available(count);
    Check(
        vkEnumerateInstanceExtensionProperties(nullptr, &count, available.data()),
        "Listing Vulkan instance extensions"
    );
    return available;
}

std::vector<const char*> ChooseExtensions()
{
    const std::vector<VkExtensionProperties> available = ListAvailableExtensions();

    std::vector<const char*> wanted = {
        VK_EXT_DEBUG_UTILS_EXTENSION_NAME,
        VK_KHR_SURFACE_EXTENSION_NAME,
        VK_KHR_WAYLAND_SURFACE_EXTENSION_NAME,
        VK_KHR_XLIB_SURFACE_EXTENSION_NAME,
        VK_KHR_XCB_SURFACE_EXTENSION_NAME,
        VK_EXT_HEADLESS_SURFACE_EXTENSION_NAME,
        VK_EXT_SWAPCHAIN_COLOR_SPACE_EXTENSION_NAME,
    };
#ifdef _WIN32
    wanted.push_back(VK_KHR_WIN32_SURFACE_EXTENSION_NAME);
#endif

    std::vector<const char*> chosen;
    for (const char* name : wanted)
    {
        const auto is_named = [name](const VkExtensionProperties& extension) {
            return std::strcmp(extension.extensionName, name) == 0;
        };
        if (std::any_of(available.begin(), available.end(), is_named))
            chosen.push_back(name);
    }
    return chosen;
}

template <typename Function>
Function LoadFunction(VkInstance instance, const char* name)
{
    const PFN_vkVoidFunction function = vkGetInstanceProcAddr(instance, name);
    if (!function)
        throw DriverError("The Vulkan loader has no {}", name);
    return reinterpret_cast<Function>(function);
}

std::optional<VulkanDebugFunctions> LoadDebugFunctions(
    VkInstance instance,
    const std::vector<const char*>& extensions
)
{
    if (!HasExtension(extensions, VK_EXT_DEBUG_UTILS_EXTENSION_NAME))
        return std::nullopt;

    VulkanDebugFunctions functions;
    functions.cmd_begin_label =
        LoadFunction<PFN_vkCmdBeginDebugUtilsLabelEXT>(instance, "vkCmdBeginDebugUtilsLabelEXT");
    functions.cmd_end_label =
        LoadFunction<PFN_vkCmdEndDebugUtilsLabelEXT>(instance, "vkCmdEndDebugUtilsLabelEXT");
    functions.set_object_name =
        LoadFunction<PFN_vkSetDebugUtilsObjectNameEXT>(instance, "vkSetDebugUtilsObjectNameEXT");
    return functions;
}

VKAPI_ATTR VkBool32 VKAPI_CALL ReportMessage(
    VkDebugUtilsMessageSeverityFlagBitsEXT severity,
    VkDebugUtilsMessageTypeFlagsEXT,
    const VkDebugUtilsMessengerCallbackDataEXT* message,
    void*
) noexcept
{
    const std::string text = message->pMessageIdName
                                 ? FormatText("[{}] {}", message->pMessageIdName, message->pMessage)
                                 : std::string(message->pMessage);
    if (severity >= VK_DEBUG_UTILS_MESSAGE_SEVERITY_ERROR_BIT_EXT)
        LogError("Vulkan {}", text);
    else
        LogWarning("Vulkan {}", text);
    return VK_FALSE;
}

std::optional<VulkanHandle<VkDebugUtilsMessengerEXT>> CreateMessenger(
    VkInstance instance,
    const std::vector<const char*>& extensions
)
{
    if (!HasExtension(extensions, VK_EXT_DEBUG_UTILS_EXTENSION_NAME))
        return std::nullopt;

    const auto create = LoadFunction<PFN_vkCreateDebugUtilsMessengerEXT>(
        instance, "vkCreateDebugUtilsMessengerEXT"
    );
    const auto destroy = LoadFunction<PFN_vkDestroyDebugUtilsMessengerEXT>(
        instance, "vkDestroyDebugUtilsMessengerEXT"
    );

    VkDebugUtilsMessengerCreateInfoEXT info = {};
    info.sType = VK_STRUCTURE_TYPE_DEBUG_UTILS_MESSENGER_CREATE_INFO_EXT;
    info.messageSeverity = VK_DEBUG_UTILS_MESSAGE_SEVERITY_WARNING_BIT_EXT |
                           VK_DEBUG_UTILS_MESSAGE_SEVERITY_ERROR_BIT_EXT;
    info.messageType = VK_DEBUG_UTILS_MESSAGE_TYPE_GENERAL_BIT_EXT |
                       VK_DEBUG_UTILS_MESSAGE_TYPE_VALIDATION_BIT_EXT |
                       VK_DEBUG_UTILS_MESSAGE_TYPE_PERFORMANCE_BIT_EXT;
    info.pfnUserCallback = ReportMessage;

    VkDebugUtilsMessengerEXT messenger = VK_NULL_HANDLE;
    Check(create(instance, &info, nullptr, &messenger), "Creating the Vulkan debug messenger");
    return std::optional<VulkanHandle<VkDebugUtilsMessengerEXT>>(
        std::in_place, messenger, [instance, destroy](VkDebugUtilsMessengerEXT owned) {
            destroy(instance, owned, nullptr);
        }
    );
}

VulkanHandle<VkInstance> CreateInstance(
    const std::vector<const char*>& extensions,
    const VulkanInstanceCreator& create_instance
)
{
    VkApplicationInfo application = {};
    application.sType = VK_STRUCTURE_TYPE_APPLICATION_INFO;
    application.pEngineName = "chrono_compute";
    application.apiVersion = VK_API_VERSION_1_3;

    VkInstanceCreateInfo info = {};
    info.sType = VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO;
    info.pApplicationInfo = &application;
    info.enabledExtensionCount = static_cast<uint32_t>(extensions.size());
    info.ppEnabledExtensionNames = extensions.data();

    const VkInstance instance = create_instance(info);
    if (instance == VK_NULL_HANDLE)
        throw DriverError("Creating the Vulkan instance gave no instance");
    LoadFunctions(instance);
    return {instance, [](VkInstance owned) { vkDestroyInstance(owned, nullptr); }};
}

}  // namespace

VkInstance CreateInstanceHandle(const VkInstanceCreateInfo& info)
{
    VkInstance instance = VK_NULL_HANDLE;
    Check(vkCreateInstance(&info, nullptr, &instance), "Creating the Vulkan instance");
    return instance;
}

VulkanInstance::VulkanInstance(const VulkanInstanceCreator& create_instance)
    : m_extensions(ChooseExtensions()),
      m_instance(CreateInstance(m_extensions, create_instance)),
      m_debug_functions(LoadDebugFunctions(m_instance.Get(), m_extensions)),
      m_messenger(CreateMessenger(m_instance.Get(), m_extensions))
{
}

VkInstance VulkanInstance::GetHandle() const
{
    return m_instance.Get();
}

std::vector<VkPhysicalDevice> VulkanInstance::ListPhysicalDevices() const
{
    const VkInstance instance = m_instance.Get();
    uint32_t count = 0;
    Check(vkEnumeratePhysicalDevices(instance, &count, nullptr), "Counting Vulkan devices");
    std::vector<VkPhysicalDevice> devices(count);
    Check(vkEnumeratePhysicalDevices(instance, &count, devices.data()), "Listing Vulkan devices");
    return devices;
}

bool VulkanInstance::HasExtension(const char* name) const
{
    return chrono_compute::HasExtension(m_extensions, name);
}

const std::optional<VulkanDebugFunctions>& VulkanInstance::GetDebugFunctions() const
{
    return m_debug_functions;
}

}  // namespace chrono_compute

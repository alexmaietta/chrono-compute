// SPDX-License-Identifier: BSD-3-Clause

#include "chrono_compute/runtime/backends/vulkan/VulkanSurface.h"

#include <algorithm>
#include <array>
#include <cstdint>
#include <limits>
#include <optional>
#include <variant>
#include <vector>

#include "chrono_compute/runtime/backends/vulkan/VulkanPlatform.h"

namespace chrono_compute {

namespace {

template <typename Function>
Function LoadInstanceFunction(VkInstance instance, const char* name)
{
    const PFN_vkVoidFunction function = vkGetInstanceProcAddr(instance, name);
    if (!function)
        throw DriverError("The Vulkan loader has no {}", name);
    return reinterpret_cast<Function>(function);
}

void RequireInstanceExtension(const VulkanInstance& instance, const char* extension)
{
    if (!instance.HasExtension(extension))
        throw UnsupportedError(
            "Presenting to this surface needs the Vulkan loader's {}", extension
        );
}

VkSurfaceKHR CreateNativeSurface(
    const VulkanInstance& instance,
    const display::WaylandSurface& native
)
{
    RequireInstanceExtension(instance, VK_KHR_WAYLAND_SURFACE_EXTENSION_NAME);
    const auto create = LoadInstanceFunction<PFN_vkCreateWaylandSurfaceKHR>(
        instance.GetHandle(), "vkCreateWaylandSurfaceKHR"
    );

    VkWaylandSurfaceCreateInfoKHR info = {};
    info.sType = VK_STRUCTURE_TYPE_WAYLAND_SURFACE_CREATE_INFO_KHR;
    info.display = static_cast<wl_display*>(native.display);
    info.surface = static_cast<wl_surface*>(native.surface);

    VkSurfaceKHR surface = VK_NULL_HANDLE;
    Check(create(instance.GetHandle(), &info, nullptr, &surface), "Creating a Wayland surface");
    return surface;
}

VkSurfaceKHR CreateNativeSurface(const VulkanInstance& instance, const display::XlibSurface& native)
{
    RequireInstanceExtension(instance, VK_KHR_XLIB_SURFACE_EXTENSION_NAME);
    const auto create = LoadInstanceFunction<PFN_vkCreateXlibSurfaceKHR>(
        instance.GetHandle(), "vkCreateXlibSurfaceKHR"
    );

    VkXlibSurfaceCreateInfoKHR info = {};
    info.sType = VK_STRUCTURE_TYPE_XLIB_SURFACE_CREATE_INFO_KHR;
    info.dpy = static_cast<Display*>(native.display);
    info.window = native.window;

    VkSurfaceKHR surface = VK_NULL_HANDLE;
    Check(create(instance.GetHandle(), &info, nullptr, &surface), "Creating an Xlib surface");
    return surface;
}

VkSurfaceKHR CreateNativeSurface(const VulkanInstance& instance, const display::XcbSurface& native)
{
    RequireInstanceExtension(instance, VK_KHR_XCB_SURFACE_EXTENSION_NAME);
    const auto create = LoadInstanceFunction<PFN_vkCreateXcbSurfaceKHR>(
        instance.GetHandle(), "vkCreateXcbSurfaceKHR"
    );

    VkXcbSurfaceCreateInfoKHR info = {};
    info.sType = VK_STRUCTURE_TYPE_XCB_SURFACE_CREATE_INFO_KHR;
    info.connection = static_cast<xcb_connection_t*>(native.connection);
    info.window = native.window;

    VkSurfaceKHR surface = VK_NULL_HANDLE;
    Check(create(instance.GetHandle(), &info, nullptr, &surface), "Creating an Xcb surface");
    return surface;
}

#ifdef _WIN32
VkSurfaceKHR CreateNativeSurface(
    const VulkanInstance& instance,
    const display::Win32Surface& native
)
{
    RequireInstanceExtension(instance, VK_KHR_WIN32_SURFACE_EXTENSION_NAME);
    const auto create = LoadInstanceFunction<PFN_vkCreateWin32SurfaceKHR>(
        instance.GetHandle(), "vkCreateWin32SurfaceKHR"
    );

    VkWin32SurfaceCreateInfoKHR info = {};
    info.sType = VK_STRUCTURE_TYPE_WIN32_SURFACE_CREATE_INFO_KHR;
    info.hinstance = static_cast<HINSTANCE>(native.instance);
    info.hwnd = static_cast<HWND>(native.window);

    VkSurfaceKHR surface = VK_NULL_HANDLE;
    Check(create(instance.GetHandle(), &info, nullptr, &surface), "Creating a Win32 surface");
    return surface;
}
#else
VkSurfaceKHR CreateNativeSurface(const VulkanInstance&, const display::Win32Surface&)
{
    throw UnsupportedError("Win32 surfaces exist only on Windows");
}
#endif

VkSurfaceKHR CreateNativeSurface(const VulkanInstance&, const display::MetalLayerSurface&)
{
    throw UnsupportedError("Metal layers show frames of Metal devices");
}

VkSurfaceKHR CreateNativeSurface(const VulkanInstance& instance, const display::HeadlessSurface&)
{
    RequireInstanceExtension(instance, VK_EXT_HEADLESS_SURFACE_EXTENSION_NAME);
    const auto create = LoadInstanceFunction<PFN_vkCreateHeadlessSurfaceEXT>(
        instance.GetHandle(), "vkCreateHeadlessSurfaceEXT"
    );

    VkHeadlessSurfaceCreateInfoEXT info = {};
    info.sType = VK_STRUCTURE_TYPE_HEADLESS_SURFACE_CREATE_INFO_EXT;

    VkSurfaceKHR surface = VK_NULL_HANDLE;
    Check(create(instance.GetHandle(), &info, nullptr, &surface), "Creating a headless surface");
    return surface;
}

bool SupportsBlitTarget(VkPhysicalDevice device, VkFormat format)
{
    VkFormatProperties properties;
    vkGetPhysicalDeviceFormatProperties(device, format, &properties);
    return (properties.optimalTilingFeatures & VK_FORMAT_FEATURE_BLIT_DST_BIT) != 0;
}

std::vector<VkSurfaceFormatKHR> ListBlitFormats(VkPhysicalDevice device, VkSurfaceKHR surface)
{
    uint32_t count = 0;
    Check(
        vkGetPhysicalDeviceSurfaceFormatsKHR(device, surface, &count, nullptr),
        "Counting surface formats"
    );
    std::vector<VkSurfaceFormatKHR> formats(count);
    Check(
        vkGetPhysicalDeviceSurfaceFormatsKHR(device, surface, &count, formats.data()),
        "Listing surface formats"
    );

    const auto refuses_blits = [device](const VkSurfaceFormatKHR& candidate) {
        return !SupportsBlitTarget(device, candidate.format);
    };
    formats.erase(std::remove_if(formats.begin(), formats.end(), refuses_blits), formats.end());
    return formats;
}

struct SurfaceEncoding {
    VkColorSpaceKHR color_space;
    std::vector<VkFormat> preferred;
};

SurfaceEncoding DescribeEncoding(display::ColorSpace color_space)
{
    switch (color_space)
    {
    case display::ColorSpace::Srgb:
        return {
            VK_COLOR_SPACE_SRGB_NONLINEAR_KHR, {VK_FORMAT_B8G8R8A8_UNORM, VK_FORMAT_R8G8B8A8_UNORM}
        };
    case display::ColorSpace::Hdr10:
        return {
            VK_COLOR_SPACE_HDR10_ST2084_EXT,
            {VK_FORMAT_A2B10G10R10_UNORM_PACK32, VK_FORMAT_A2R10G10B10_UNORM_PACK32}
        };
    case display::ColorSpace::ScRgb:
        return {VK_COLOR_SPACE_EXTENDED_SRGB_LINEAR_EXT, {VK_FORMAT_R16G16B16A16_SFLOAT}};
    }
    throw ArgumentError("Unknown color space {}", static_cast<int>(color_space));
}

std::optional<VkSurfaceFormatKHR> FindSurfaceFormat(
    const std::vector<VkSurfaceFormatKHR>& formats,
    display::ColorSpace color_space
)
{
    const SurfaceEncoding encoding = DescribeEncoding(color_space);
    for (const VkFormat format : encoding.preferred)
    {
        for (const VkSurfaceFormatKHR& candidate : formats)
        {
            if (candidate.format == format && candidate.colorSpace == encoding.color_space)
                return candidate;
        }
    }

    const auto is_standard = [](const VkSurfaceFormatKHR& candidate) {
        return candidate.colorSpace == VK_COLOR_SPACE_SRGB_NONLINEAR_KHR;
    };
    const auto standard = std::find_if(formats.begin(), formats.end(), is_standard);
    const bool accepts_any_format = color_space == display::ColorSpace::Srgb;
    if (accepts_any_format && standard != formats.end())
        return *standard;
    return std::nullopt;
}

}  // namespace

VulkanHandle<VkSurfaceKHR> CreateVulkanSurface(
    const VulkanInstance& instance,
    const display::NativeSurface& native
)
{
    const VkSurfaceKHR surface =
        std::visit([&](const auto& kind) { return CreateNativeSurface(instance, kind); }, native);
    const VkInstance handle = instance.GetHandle();
    return {surface, [handle](VkSurfaceKHR owned) { vkDestroySurfaceKHR(handle, owned, nullptr); }};
}

std::vector<display::ColorSpace> ListSurfaceColorSpaces(
    VkPhysicalDevice device,
    VkSurfaceKHR surface
)
{
    const std::vector<VkSurfaceFormatKHR> formats = ListBlitFormats(device, surface);
    std::vector<display::ColorSpace> offered;
    for (const display::ColorSpace color_space :
         {display::ColorSpace::Srgb, display::ColorSpace::Hdr10, display::ColorSpace::ScRgb})
    {
        if (FindSurfaceFormat(formats, color_space))
            offered.push_back(color_space);
    }
    return offered;
}

VkSurfaceFormatKHR ChooseSurfaceFormat(
    VkPhysicalDevice device,
    VkSurfaceKHR surface,
    display::ColorSpace color_space
)
{
    const std::vector<VkSurfaceFormatKHR> formats = ListBlitFormats(device, surface);
    const std::optional<VkSurfaceFormatKHR> found = FindSurfaceFormat(formats, color_space);
    if (!found)
        throw UnsupportedError(
            "No format of this surface can receive image blits in the requested color space"
        );
    return *found;
}

VkPresentModeKHR ChoosePresentMode(
    VkPhysicalDevice device,
    VkSurfaceKHR surface,
    display::PresentMode requested
)
{
    uint32_t count = 0;
    Check(
        vkGetPhysicalDeviceSurfacePresentModesKHR(device, surface, &count, nullptr),
        "Counting present modes"
    );
    std::vector<VkPresentModeKHR> offered(count);
    Check(
        vkGetPhysicalDeviceSurfacePresentModesKHR(device, surface, &count, offered.data()),
        "Listing present modes"
    );

    VkPresentModeKHR wanted = VK_PRESENT_MODE_FIFO_KHR;
    switch (requested)
    {
    case display::PresentMode::Fifo:
        wanted = VK_PRESENT_MODE_FIFO_KHR;
        break;
    case display::PresentMode::Mailbox:
        wanted = VK_PRESENT_MODE_MAILBOX_KHR;
        break;
    case display::PresentMode::Immediate:
        wanted = VK_PRESENT_MODE_IMMEDIATE_KHR;
        break;
    }

    const bool is_offered = std::find(offered.begin(), offered.end(), wanted) != offered.end();
    return is_offered ? wanted : VK_PRESENT_MODE_FIFO_KHR;
}

void RequirePresentSupport(const VulkanContext& context, VkSurfaceKHR surface)
{
    VkBool32 supported = VK_FALSE;
    Check(
        vkGetPhysicalDeviceSurfaceSupportKHR(
            context.GetPhysicalDevice(),
            context.GetQueueFamily(QueueKind::Graphics),
            surface,
            &supported
        ),
        "Checking surface support"
    );
    if (supported != VK_TRUE)
        throw UnsupportedError("{} cannot present to this surface", context.GetDeviceName());
}

VkExtent2D ChooseExtent(const VkSurfaceCapabilitiesKHR& capabilities, VkExtent2D requested)
{
    constexpr uint32_t extent_follows_swapchain = std::numeric_limits<uint32_t>::max();
    if (capabilities.currentExtent.width != extent_follows_swapchain)
        return capabilities.currentExtent;

    return {
        std::clamp(
            requested.width, capabilities.minImageExtent.width, capabilities.maxImageExtent.width
        ),
        std::clamp(
            requested.height, capabilities.minImageExtent.height, capabilities.maxImageExtent.height
        )
    };
}

uint32_t ChooseImageCount(const VkSurfaceCapabilitiesKHR& capabilities)
{
    const uint32_t wanted = capabilities.minImageCount + 1;
    const bool has_maximum = capabilities.maxImageCount > 0;
    return has_maximum ? std::min(wanted, capabilities.maxImageCount) : wanted;
}

VkCompositeAlphaFlagBitsKHR ChooseCompositeAlpha(const VkSurfaceCapabilitiesKHR& capabilities)
{
    const std::array preferred = {
        VK_COMPOSITE_ALPHA_OPAQUE_BIT_KHR,
        VK_COMPOSITE_ALPHA_INHERIT_BIT_KHR,
        VK_COMPOSITE_ALPHA_PRE_MULTIPLIED_BIT_KHR,
        VK_COMPOSITE_ALPHA_POST_MULTIPLIED_BIT_KHR,
    };
    for (VkCompositeAlphaFlagBitsKHR alpha : preferred)
    {
        if (capabilities.supportedCompositeAlpha & alpha)
            return alpha;
    }
    throw UnsupportedError("The surface offers no composite alpha mode");
}

}  // namespace chrono_compute

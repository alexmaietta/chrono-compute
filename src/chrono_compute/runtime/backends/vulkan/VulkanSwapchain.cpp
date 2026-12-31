// SPDX-License-Identifier: BSD-3-Clause

#include "chrono_compute/runtime/backends/vulkan/VulkanSwapchain.h"

#include <algorithm>
#include <array>
#include <chrono>
#include <cstdint>
#include <utility>
#include <variant>

#include "chrono_compute/runtime/backends/vulkan/VulkanBuffer.h"
#include "chrono_compute/runtime/backends/vulkan/VulkanSurface.h"
#include "chrono_compute/runtime/core/Logger.h"

namespace chrono_compute {

namespace {

VkSemaphore CreateBinarySemaphore(VkDevice device)
{
    VkSemaphoreCreateInfo info = {};
    info.sType = VK_STRUCTURE_TYPE_SEMAPHORE_CREATE_INFO;

    VkSemaphore semaphore = VK_NULL_HANDLE;
    Check(vkCreateSemaphore(device, &info, nullptr, &semaphore), "Creating a semaphore");
    return semaphore;
}

VkFilter ChooseBlitFilter(VkPhysicalDevice device, VkFormat format)
{
    VkFormatProperties properties;
    vkGetPhysicalDeviceFormatProperties(device, format, &properties);

    const VkFormatFeatureFlags features = properties.optimalTilingFeatures;
    if ((features & VK_FORMAT_FEATURE_BLIT_SRC_BIT) == 0)
        throw UnsupportedError(
            "This device cannot blit pixels of format {}", static_cast<int>(format)
        );
    const bool filters_linearly =
        (features & VK_FORMAT_FEATURE_SAMPLED_IMAGE_FILTER_LINEAR_BIT) != 0;
    return filters_linearly ? VK_FILTER_LINEAR : VK_FILTER_NEAREST;
}

}  // namespace

VulkanSwapchainImages::VulkanSwapchainImages(
    VkDevice device,
    VkSwapchainKHR swapchain,
    VkExtent2D image_extent
)
    : handle(device, swapchain, vkDestroySwapchainKHR),
      extent(image_extent)
{
    uint32_t count = 0;
    Check(vkGetSwapchainImagesKHR(device, swapchain, &count, nullptr), "Counting swapchain images");
    images.resize(count);
    Check(
        vkGetSwapchainImagesKHR(device, swapchain, &count, images.data()),
        "Listing swapchain images"
    );

    for (uint32_t index = 0; index < count; ++index)
        ready_to_present.emplace_back(device, CreateBinarySemaphore(device), vkDestroySemaphore);
}

VulkanAcquireSlot::VulkanAcquireSlot(VkDevice device)
    : acquired(device, CreateBinarySemaphore(device), vkDestroySemaphore)
{
}

VulkanSwapchain::VulkanSwapchain(
    std::shared_ptr<const VulkanContext> context,
    const SwapchainDesc& desc
)
    : m_context(std::move(context)),
      m_surface(CreateVulkanSurface(m_context->GetInstance(), desc.surface)),
      m_requested_extent{desc.width, desc.height}
{
    RequirePresentSupport(*m_context, m_surface.Get());
    m_format = ChooseSurfaceFormat(m_context->GetPhysicalDevice(), m_surface.Get(), m_color_space);
    m_present_mode =
        ChoosePresentMode(m_context->GetPhysicalDevice(), m_surface.Get(), desc.present_mode);
    Rebuild();
}

VulkanSwapchain::~VulkanSwapchain()
{
    try
    {
        WaitForPresents();
    }
    catch (const Error& error)
    {
        LogWarning("A swapchain was left unfreed, {}", error.what());
        Abandon();
    }
}

uint32_t VulkanSwapchain::GetWidth() const
{
    return m_images ? m_images->extent.width : m_requested_extent.width;
}

uint32_t VulkanSwapchain::GetHeight() const
{
    return m_images ? m_images->extent.height : m_requested_extent.height;
}

display::ColorSpace VulkanSwapchain::GetColorSpace() const
{
    return m_color_space;
}

std::vector<display::ColorSpace> VulkanSwapchain::ListColorSpaces() const
{
    return ListSurfaceColorSpaces(m_context->GetPhysicalDevice(), m_surface.Get());
}

void VulkanSwapchain::SetColorSpace(display::ColorSpace color_space)
{
    if (color_space == m_color_space)
        return;

    RequireOffered(ListColorSpaces(), color_space);
    m_format = ChooseSurfaceFormat(m_context->GetPhysicalDevice(), m_surface.Get(), color_space);
    m_color_space = color_space;
    m_is_stale = true;
}

void VulkanSwapchain::Resize(uint32_t width, uint32_t height)
{
    m_requested_extent = {width, height};
    m_is_stale = true;
}

void VulkanSwapchain::Acquire(IQueue& queue)
{
    m_queue = static_cast<VulkanQueue&>(queue);

    constexpr int attempt_limit = 2;
    for (int attempt = 0; attempt < attempt_limit; ++attempt)
    {
        if (m_is_stale)
            Rebuild();
        if (!m_images)
            return;

        AcquireImage();
        if (m_acquired || !m_is_stale)
            return;
    }
    throw DriverError("The swapchain stayed out of date after it was rebuilt");
}

void VulkanSwapchain::Record(ICommandList& commands, const PresentSource& source)
{
    if (!m_acquired)
        return;

    VulkanCommandList& list = static_cast<VulkanCommandList&>(commands);
    try
    {
        list.RequireGraphicsQueue("Presenting");
        const VulkanCommandAccess transfer = {
            VK_PIPELINE_STAGE_TRANSFER_BIT,
            VK_ACCESS_TRANSFER_READ_BIT,
            VK_ACCESS_TRANSFER_WRITE_BIT
        };
        const VkCommandBuffer recording = list.BeginCommand(transfer);
        const VulkanTexture& shown =
            std::holds_alternative<PresentPixels>(source)
                ? StagePixels(recording, std::get<PresentPixels>(source))
                : static_cast<const VulkanTexture&>(
                      RequireShownTexture(std::get<PresentTexture>(source).texture)
                  );
        RecordBlit(recording, shown);
    }
    catch (...)
    {
        m_acquired.reset();
        m_is_stale = true;
        throw;
    }

    VulkanQueue& queue = m_queue->get();
    queue.WaitSemaphore(m_slots[m_acquired->slot].acquired.Get());
    queue.SignalSemaphore(m_images->ready_to_present[m_acquired->image].Get());
}

void VulkanSwapchain::Present(IQueue& queue, const IFence& fence, uint64_t value)
{
    if (!m_acquired)
        return;

    const PresentMark mark = {fence, value};
    m_slots[m_acquired->slot].consumed = mark;
    m_last_present = mark;

    const VkSemaphore ready = m_images->ready_to_present[m_acquired->image].Get();
    const VkSwapchainKHR swapchain = m_images->handle.Get();
    const uint32_t image = m_acquired->image;
    m_acquired.reset();

    VkPresentInfoKHR info = {};
    info.sType = VK_STRUCTURE_TYPE_PRESENT_INFO_KHR;
    info.waitSemaphoreCount = 1;
    info.pWaitSemaphores = &ready;
    info.swapchainCount = 1;
    info.pSwapchains = &swapchain;
    info.pImageIndices = &image;

    const VkResult result = static_cast<VulkanQueue&>(queue).Present(info);
    const bool is_stale = result == VK_ERROR_OUT_OF_DATE_KHR || result == VK_SUBOPTIMAL_KHR;
    if (is_stale)
        m_is_stale = true;
    else
        Check(result, "Presenting a swapchain image");
}

void VulkanSwapchain::WaitForPresents()
{
    if (m_last_present)
        m_last_present->fence.get().Wait(m_last_present->value);
    if (m_queue)
        m_queue->get().WaitIdle();
}

void VulkanSwapchain::Abandon() noexcept
{
    m_surface.Abandon();
    for (VulkanAcquireSlot& slot : m_slots)
        slot.acquired.Abandon();
    if (m_images)
    {
        m_images->handle.Abandon();
        for (VulkanHandle<VkSemaphore>& ready : m_images->ready_to_present)
            ready.Abandon();
    }
    static_cast<void>(m_staging.release());
}

void VulkanSwapchain::Rebuild()
{
    WaitForPresents();
    m_is_stale = false;

    const VkPhysicalDevice physical_device = m_context->GetPhysicalDevice();
    VkSurfaceCapabilitiesKHR capabilities;
    Check(
        vkGetPhysicalDeviceSurfaceCapabilitiesKHR(physical_device, m_surface.Get(), &capabilities),
        "Reading surface capabilities"
    );
    if ((capabilities.supportedUsageFlags & VK_IMAGE_USAGE_TRANSFER_DST_BIT) == 0)
        throw UnsupportedError("This surface cannot receive copied images");

    const VkExtent2D extent = ChooseExtent(capabilities, m_requested_extent);
    const bool has_area = extent.width > 0 && extent.height > 0;
    if (!has_area)
    {
        m_slots.clear();
        m_images.reset();
        return;
    }

    VkSwapchainCreateInfoKHR info = {};
    info.sType = VK_STRUCTURE_TYPE_SWAPCHAIN_CREATE_INFO_KHR;
    info.surface = m_surface.Get();
    info.minImageCount = ChooseImageCount(capabilities);
    info.imageFormat = m_format.format;
    info.imageColorSpace = m_format.colorSpace;
    info.imageExtent = extent;
    info.imageArrayLayers = 1;
    info.imageUsage = VK_IMAGE_USAGE_TRANSFER_DST_BIT;
    info.imageSharingMode = VK_SHARING_MODE_EXCLUSIVE;
    info.preTransform = capabilities.currentTransform;
    info.compositeAlpha = ChooseCompositeAlpha(capabilities);
    info.presentMode = m_present_mode;
    info.clipped = VK_TRUE;
    info.oldSwapchain = m_images ? m_images->handle.Get() : VK_NULL_HANDLE;

    const VkDevice device = m_context->GetDevice();
    VkSwapchainKHR swapchain = VK_NULL_HANDLE;
    Check(vkCreateSwapchainKHR(device, &info, nullptr, &swapchain), "Creating a swapchain");

    m_slots.clear();
    m_images.reset();
    m_images.emplace(device, swapchain, extent);

    const size_t slot_count = m_images->images.size() + 1;
    for (size_t slot = 0; slot < slot_count; ++slot)
        m_slots.emplace_back(device);
    m_next_slot = 0;
}

void VulkanSwapchain::AcquireImage()
{
    m_acquired.reset();
    VulkanAcquireSlot& slot = m_slots[m_next_slot];
    if (slot.consumed)
        slot.consumed->fence.get().Wait(slot.consumed->value);

    constexpr std::chrono::nanoseconds longest_wait = std::chrono::seconds(1);
    uint32_t image = 0;
    const VkResult result = vkAcquireNextImageKHR(
        m_context->GetDevice(),
        m_images->handle.Get(),
        static_cast<uint64_t>(longest_wait.count()),
        slot.acquired.Get(),
        VK_NULL_HANDLE,
        &image
    );
    const bool has_no_free_image = result == VK_TIMEOUT || result == VK_NOT_READY;
    if (has_no_free_image)
    {
        SkipFrame();
        return;
    }
    if (result == VK_ERROR_OUT_OF_DATE_KHR)
    {
        m_is_stale = true;
        return;
    }
    if (result == VK_SUBOPTIMAL_KHR)
        m_is_stale = true;
    else
        Check(result, "Acquiring a swapchain image");

    m_is_skipping = false;
    slot.consumed.reset();
    m_acquired = AcquiredImage{image, m_next_slot};
    m_next_slot = (m_next_slot + 1) % m_slots.size();
}

void VulkanSwapchain::SkipFrame()
{
    if (m_last_present)
        m_last_present->fence.get().Wait(m_last_present->value);
    if (!m_is_skipping)
        LogInfo("The window takes no new images, its frames are skipped until it does");
    m_is_skipping = true;
}

const VulkanTexture& VulkanSwapchain::StagePixels(
    VkCommandBuffer commands,
    const PresentPixels& pixels
)
{
    const TextureDesc desc = DescribeStaging(pixels);
    if (!m_staging || !HoldsPixels(*m_staging, pixels))
    {
        if (m_last_present)
            m_last_present->fence.get().Wait(m_last_present->value);
        m_staging.reset();
        m_staging = std::make_unique<VulkanTexture>(m_context, desc);
    }

    const VkBuffer buffer = static_cast<const VulkanBuffer&>(pixels.buffer).GetHandle();
    m_staging->RecordWrite(commands, {buffer, pixels.offset, DescribeLevelRegion(desc, 0)});
    return *m_staging;
}

void VulkanSwapchain::RecordBlit(VkCommandBuffer commands, const VulkanTexture& shown) const
{
    const VkFilter filter = ChooseBlitFilter(
        m_context->GetPhysicalDevice(), DescribeVulkanFormat(shown.GetDesc().format)
    );
    const VkImage target = m_images->images[m_acquired->image];
    const VkImageSubresourceRange color = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1};

    RecordTransition(
        commands,
        {target,
         color,
         VK_IMAGE_LAYOUT_UNDEFINED,
         VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
         VK_PIPELINE_STAGE_TRANSFER_BIT,
         0,
         VK_PIPELINE_STAGE_TRANSFER_BIT,
         VK_ACCESS_TRANSFER_WRITE_BIT}
    );
    shown.RecordBlit(commands, {target, m_images->extent, filter});
    RecordTransition(
        commands,
        {target,
         color,
         VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
         VK_IMAGE_LAYOUT_PRESENT_SRC_KHR,
         VK_PIPELINE_STAGE_TRANSFER_BIT,
         VK_ACCESS_TRANSFER_WRITE_BIT,
         VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT,
         0}
    );
}

}  // namespace chrono_compute

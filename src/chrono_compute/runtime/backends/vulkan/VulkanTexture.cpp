// SPDX-License-Identifier: BSD-3-Clause

#include "chrono_compute/runtime/backends/vulkan/VulkanTexture.h"

#include <algorithm>
#include <cstdint>
#include <deque>
#include <utility>
#include <vector>

#include "chrono_compute/runtime/backends/vulkan/VulkanRequirements.h"

namespace chrono_compute {

namespace {

VkImageUsageFlags DescribeVulkanUsage(const TextureDesc& desc)
{
    const VkImageUsageFlags render_target = desc.format == TextureFormat::D32Float
                                                ? VK_IMAGE_USAGE_DEPTH_STENCIL_ATTACHMENT_BIT
                                                : VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT;
    const std::pair<TextureUsage, VkImageUsageFlags> usages[] = {
        {TextureUsage::Sampled, VK_IMAGE_USAGE_SAMPLED_BIT},
        {TextureUsage::Storage, VK_IMAGE_USAGE_STORAGE_BIT},
        {TextureUsage::CopySource, VK_IMAGE_USAGE_TRANSFER_SRC_BIT},
        {TextureUsage::CopyTarget, VK_IMAGE_USAGE_TRANSFER_DST_BIT},
        {TextureUsage::RenderTarget, render_target},
    };

    VkImageUsageFlags flags = 0;
    for (const auto& [usage, flag] : usages)
        if (HasUsage(desc.usage, usage))
            flags |= flag;
    return flags;
}

VkFormat DescribeStorageFormat(TextureFormat format)
{
    switch (DescribeTexelBlock(format).size)
    {
    case 1:
        return VK_FORMAT_R8_UINT;
    case 2:
        return VK_FORMAT_R16_UINT;
    case 4:
        return VK_FORMAT_R32_UINT;
    case 8:
        return VK_FORMAT_R32G32_UINT;
    default:
        return VK_FORMAT_R32G32B32A32_UINT;
    }
}

VkImageCreateFlags DescribeImageFlags(const TextureDesc& desc)
{
    VkImageCreateFlags flags = 0;
    if (desc.dimension == TextureDimension::TextureCube)
        flags |= VK_IMAGE_CREATE_CUBE_COMPATIBLE_BIT;
    if (HasUsage(desc.usage, TextureUsage::Storage))
        flags |= VK_IMAGE_CREATE_MUTABLE_FORMAT_BIT | VK_IMAGE_CREATE_EXTENDED_USAGE_BIT;
    return flags;
}

VkImageCreateInfo DescribeImage(const VulkanContext& context, const TextureDesc& desc)
{
    const VkImageType type = desc.dimension == TextureDimension::Texture1D   ? VK_IMAGE_TYPE_1D
                             : desc.dimension == TextureDimension::Texture3D ? VK_IMAGE_TYPE_3D
                                                                             : VK_IMAGE_TYPE_2D;

    VkImageCreateInfo image = {};
    image.sType = VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO;
    image.flags = DescribeImageFlags(desc);
    image.imageType = type;
    image.format = DescribeVulkanFormat(desc.format);
    image.extent = {desc.width, desc.height, desc.depth};
    image.mipLevels = desc.mip_count;
    image.arrayLayers = desc.layer_count;
    image.samples = VK_SAMPLE_COUNT_1_BIT;
    image.tiling = VK_IMAGE_TILING_OPTIMAL;
    image.usage = DescribeVulkanUsage(desc);
    image.initialLayout = VK_IMAGE_LAYOUT_UNDEFINED;
    const std::vector<uint32_t>& families = context.GetSharingFamilies();
    const bool is_shared = families.size() > 1;
    image.sharingMode = is_shared ? VK_SHARING_MODE_CONCURRENT : VK_SHARING_MODE_EXCLUSIVE;
    image.queueFamilyIndexCount = is_shared ? static_cast<uint32_t>(families.size()) : 0;
    image.pQueueFamilyIndices = is_shared ? families.data() : nullptr;
    return image;
}

void RequireStorageFormat(const VulkanContext& context, const TextureDesc& desc)
{
    if (!HasUsage(desc.usage, TextureUsage::Storage))
        return;

    const VkFormat format = DescribeStorageFormat(desc.format);
    VkFormatProperties properties = {};
    vkGetPhysicalDeviceFormatProperties(context.GetPhysicalDevice(), format, &properties);
    if ((properties.optimalTilingFeatures & VK_FORMAT_FEATURE_STORAGE_IMAGE_BIT) == 0)
        throw UnsupportedError(
            "{} can't write Vulkan format {} from kernels",
            context.GetDeviceName(),
            static_cast<int>(format)
        );
}

void RequireSupported(const VulkanContext& context, const VkImageCreateInfo& image)
{
    VkImageFormatProperties limits = {};
    const VkResult result = vkGetPhysicalDeviceImageFormatProperties(
        context.GetPhysicalDevice(),
        image.format,
        image.imageType,
        image.tiling,
        image.usage,
        image.flags,
        &limits
    );
    if (result != VK_ERROR_FORMAT_NOT_SUPPORTED)
        Check(result, "Querying texture support");

    const bool fits = result == VK_SUCCESS && image.extent.width <= limits.maxExtent.width &&
                      image.extent.height <= limits.maxExtent.height &&
                      image.extent.depth <= limits.maxExtent.depth &&
                      image.mipLevels <= limits.maxMipLevels &&
                      image.arrayLayers <= limits.maxArrayLayers;
    if (!fits)
        throw UnsupportedError(
            "{} can't make a {}x{}x{} texture of Vulkan format {} with {} layers, {} levels and "
            "usage {}",
            context.GetDeviceName(),
            image.extent.width,
            image.extent.height,
            image.extent.depth,
            static_cast<int>(image.format),
            image.arrayLayers,
            image.mipLevels,
            image.usage
        );
}

void RequireBlockCompression(const VulkanContext& context, const TextureDesc& desc)
{
    if (IsCompressed(desc.format) && !SupportsBlockCompression(context.GetPhysicalDevice()))
        throw UnsupportedError("{} can't sample BC compressed textures", context.GetDeviceName());
}

VulkanHandle<VkImage> CreateImage(const VulkanContext& context, const TextureDesc& desc)
{
    RequireValidDesc(desc);
    RequireBlockCompression(context, desc);
    const VkImageCreateInfo image = DescribeImage(context, desc);
    RequireSupported(context, image);
    RequireStorageFormat(context, desc);

    VmaAllocationCreateInfo allocation = {};
    allocation.usage = VMA_MEMORY_USAGE_AUTO_PREFER_DEVICE;

    const VmaAllocator allocator = context.GetAllocator();
    VkImage handle = VK_NULL_HANDLE;
    VmaAllocation memory = VK_NULL_HANDLE;
    Check(
        vmaCreateImage(allocator, &image, &allocation, &handle, &memory, nullptr),
        "Creating a texture"
    );
    return {handle, [allocator, memory](VkImage owned) {
                vmaDestroyImage(allocator, owned, memory);
            }};
}

VkExtent3D DescribeVulkanExtent(const TextureDesc& desc, uint32_t level)
{
    const TextureExtent extent = DescribeLevelExtent(desc, level);
    return {extent.width, extent.height, extent.depth};
}

VkBufferImageCopy DescribeRegionCopy(const TextureDesc& desc, const VulkanRegionCopy& copy)
{
    const TextureRegion& texels = copy.region;
    const VkImageSubresourceRange level = DescribeLevel(desc, texels.level);
    const TextureExtent limits = DescribeLevelExtent(desc, texels.level);
    const bool is_layered = desc.layer_count > 1;
    const uint32_t first_layer = is_layered ? texels.offset[2] : 0;
    const uint32_t layer_count = is_layered ? texels.extent.depth : 1;
    const uint32_t first_slice = is_layered ? 0 : texels.offset[2];
    const uint32_t slice_count = is_layered ? 1 : texels.extent.depth;

    VkBufferImageCopy region = {};
    region.bufferOffset = copy.offset;
    region.imageSubresource = {level.aspectMask, texels.level, first_layer, layer_count};
    region.imageOffset = {
        static_cast<int32_t>(texels.offset[0]),
        static_cast<int32_t>(texels.offset[1]),
        static_cast<int32_t>(first_slice)
    };
    region.imageExtent = {
        std::min(texels.extent.width, limits.width - texels.offset[0]),
        std::min(texels.extent.height, limits.height - texels.offset[1]),
        slice_count
    };
    return region;
}

std::vector<VkImageCopy> DescribeTextureCopies(const TextureDesc& desc)
{
    const VkImageAspectFlags aspect = DescribeLevel(desc, 0).aspectMask;

    std::vector<VkImageCopy> copies;
    for (uint32_t level = 0; level < desc.mip_count; ++level)
    {
        VkImageCopy copy = {};
        copy.srcSubresource = {aspect, level, 0, desc.layer_count};
        copy.dstSubresource = copy.srcSubresource;
        copy.extent = DescribeVulkanExtent(desc, level);
        copies.push_back(copy);
    }
    return copies;
}

VkImageViewType DescribeViewType(const TextureDesc& desc)
{
    const bool is_layered = desc.layer_count > 1;
    switch (desc.dimension)
    {
    case TextureDimension::Texture1D:
        return is_layered ? VK_IMAGE_VIEW_TYPE_1D_ARRAY : VK_IMAGE_VIEW_TYPE_1D;
    case TextureDimension::Texture2D:
        return is_layered ? VK_IMAGE_VIEW_TYPE_2D_ARRAY : VK_IMAGE_VIEW_TYPE_2D;
    case TextureDimension::Texture3D:
        return VK_IMAGE_VIEW_TYPE_3D;
    case TextureDimension::TextureCube:
        return VK_IMAGE_VIEW_TYPE_CUBE;
    }
    throw ArgumentError("Unknown texture dimension {}", static_cast<int>(desc.dimension));
}

struct ViewDesc {
    VkImageViewType type;
    VkFormat format;
    VkImageSubresourceRange range;
    VkImageUsageFlags usage;
};

VkImageView CreateView(VkDevice device, VkImage image, const ViewDesc& desc)
{
    VkImageViewUsageCreateInfo usage = {};
    usage.sType = VK_STRUCTURE_TYPE_IMAGE_VIEW_USAGE_CREATE_INFO;
    usage.usage = desc.usage;

    VkImageViewCreateInfo info = {};
    info.sType = VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO;
    info.pNext = &usage;
    info.image = image;
    info.viewType = desc.type;
    info.format = desc.format;
    info.subresourceRange = desc.range;

    VkImageView view = VK_NULL_HANDLE;
    Check(vkCreateImageView(device, &info, nullptr, &view), "Creating a texture view");
    return view;
}

std::optional<VulkanHandle<VkImageView>> CreateSampledView(
    VkDevice device,
    VkImage image,
    const TextureDesc& desc
)
{
    if (!HasUsage(desc.usage, TextureUsage::Sampled))
        return std::nullopt;

    VkImageSubresourceRange levels = DescribeLevel(desc, 0);
    levels.levelCount = desc.mip_count;
    return std::optional<VulkanHandle<VkImageView>>(
        std::in_place,
        device,
        CreateView(
            device,
            image,
            {DescribeViewType(desc),
             DescribeVulkanFormat(desc.format),
             levels,
             VK_IMAGE_USAGE_SAMPLED_BIT}
        ),
        vkDestroyImageView
    );
}

std::optional<VulkanHandle<VkImageView>> CreateTargetView(
    VkDevice device,
    VkImage image,
    const TextureDesc& desc
)
{
    const bool holds_colors = desc.format != TextureFormat::D32Float;
    if (!HasUsage(desc.usage, TextureUsage::RenderTarget) || !holds_colors)
        return std::nullopt;

    return std::optional<VulkanHandle<VkImageView>>(
        std::in_place,
        device,
        CreateView(
            device,
            image,
            {DescribeViewType(desc),
             DescribeVulkanFormat(desc.format),
             DescribeLevel(desc, 0),
             VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT}
        ),
        vkDestroyImageView
    );
}

std::deque<VulkanHandle<VkImageView>> CreateLevelViews(
    VkDevice device,
    VkImage image,
    const TextureDesc& desc
)
{
    std::deque<VulkanHandle<VkImageView>> views;
    if (!HasUsage(desc.usage, TextureUsage::Storage))
        return views;

    const VkImageViewType type = desc.dimension == TextureDimension::TextureCube
                                     ? VK_IMAGE_VIEW_TYPE_2D_ARRAY
                                     : DescribeViewType(desc);
    const VkFormat format = DescribeStorageFormat(desc.format);
    for (uint32_t level = 0; level < desc.mip_count; ++level)
        views.emplace_back(
            device,
            CreateView(
                device,
                image,
                {type, format, DescribeLevel(desc, level), VK_IMAGE_USAGE_STORAGE_BIT}
            ),
            vkDestroyImageView
        );
    return views;
}

}  // namespace

VkFormat DescribeVulkanFormat(TextureFormat format)
{
    switch (format)
    {
    case TextureFormat::R8Unorm:
        return VK_FORMAT_R8_UNORM;
    case TextureFormat::Rg8Unorm:
        return VK_FORMAT_R8G8_UNORM;
    case TextureFormat::Rgba8Unorm:
        return VK_FORMAT_R8G8B8A8_UNORM;
    case TextureFormat::R8Snorm:
        return VK_FORMAT_R8_SNORM;
    case TextureFormat::Rg8Snorm:
        return VK_FORMAT_R8G8_SNORM;
    case TextureFormat::Rgba8Snorm:
        return VK_FORMAT_R8G8B8A8_SNORM;
    case TextureFormat::R16Unorm:
        return VK_FORMAT_R16_UNORM;
    case TextureFormat::Rg16Unorm:
        return VK_FORMAT_R16G16_UNORM;
    case TextureFormat::Rgba16Unorm:
        return VK_FORMAT_R16G16B16A16_UNORM;
    case TextureFormat::R16Snorm:
        return VK_FORMAT_R16_SNORM;
    case TextureFormat::Rg16Snorm:
        return VK_FORMAT_R16G16_SNORM;
    case TextureFormat::Rgba16Snorm:
        return VK_FORMAT_R16G16B16A16_SNORM;
    case TextureFormat::R32Uint:
        return VK_FORMAT_R32_UINT;
    case TextureFormat::Rg32Uint:
        return VK_FORMAT_R32G32_UINT;
    case TextureFormat::Rgba32Uint:
        return VK_FORMAT_R32G32B32A32_UINT;
    case TextureFormat::R32Sint:
        return VK_FORMAT_R32_SINT;
    case TextureFormat::Rg32Sint:
        return VK_FORMAT_R32G32_SINT;
    case TextureFormat::Rgba32Sint:
        return VK_FORMAT_R32G32B32A32_SINT;
    case TextureFormat::R16Float:
        return VK_FORMAT_R16_SFLOAT;
    case TextureFormat::Rg16Float:
        return VK_FORMAT_R16G16_SFLOAT;
    case TextureFormat::Rgba16Float:
        return VK_FORMAT_R16G16B16A16_SFLOAT;
    case TextureFormat::R32Float:
        return VK_FORMAT_R32_SFLOAT;
    case TextureFormat::Rg32Float:
        return VK_FORMAT_R32G32_SFLOAT;
    case TextureFormat::Rgba32Float:
        return VK_FORMAT_R32G32B32A32_SFLOAT;
    case TextureFormat::Rgba8UnormSrgb:
        return VK_FORMAT_R8G8B8A8_SRGB;
    case TextureFormat::D32Float:
        return VK_FORMAT_D32_SFLOAT;
    case TextureFormat::Bc1RgbaUnorm:
        return VK_FORMAT_BC1_RGBA_UNORM_BLOCK;
    case TextureFormat::Bc1RgbaUnormSrgb:
        return VK_FORMAT_BC1_RGBA_SRGB_BLOCK;
    case TextureFormat::Bc2RgbaUnorm:
        return VK_FORMAT_BC2_UNORM_BLOCK;
    case TextureFormat::Bc2RgbaUnormSrgb:
        return VK_FORMAT_BC2_SRGB_BLOCK;
    case TextureFormat::Bc3RgbaUnorm:
        return VK_FORMAT_BC3_UNORM_BLOCK;
    case TextureFormat::Bc3RgbaUnormSrgb:
        return VK_FORMAT_BC3_SRGB_BLOCK;
    case TextureFormat::Bc4RUnorm:
        return VK_FORMAT_BC4_UNORM_BLOCK;
    case TextureFormat::Bc4RSnorm:
        return VK_FORMAT_BC4_SNORM_BLOCK;
    case TextureFormat::Bc5RgUnorm:
        return VK_FORMAT_BC5_UNORM_BLOCK;
    case TextureFormat::Bc5RgSnorm:
        return VK_FORMAT_BC5_SNORM_BLOCK;
    case TextureFormat::Bc6hRgbUfloat:
        return VK_FORMAT_BC6H_UFLOAT_BLOCK;
    case TextureFormat::Bc6hRgbFloat:
        return VK_FORMAT_BC6H_SFLOAT_BLOCK;
    case TextureFormat::Bc7RgbaUnorm:
        return VK_FORMAT_BC7_UNORM_BLOCK;
    case TextureFormat::Bc7RgbaUnormSrgb:
        return VK_FORMAT_BC7_SRGB_BLOCK;
    }
    throw ArgumentError("Unknown texture format {}", static_cast<int>(format));
}

VkImageSubresourceRange DescribeLevel(const TextureDesc& desc, uint32_t level)
{
    const VkImageAspectFlags aspect = desc.format == TextureFormat::D32Float
                                          ? VK_IMAGE_ASPECT_DEPTH_BIT
                                          : VK_IMAGE_ASPECT_COLOR_BIT;
    return {aspect, level, 1, 0, desc.layer_count};
}

void RecordTransition(VkCommandBuffer commands, const ImageTransition& transition)
{
    VkImageMemoryBarrier barrier = {};
    barrier.sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER;
    barrier.srcAccessMask = transition.source_access;
    barrier.dstAccessMask = transition.target_access;
    barrier.oldLayout = transition.old_layout;
    barrier.newLayout = transition.new_layout;
    barrier.srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
    barrier.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
    barrier.image = transition.image;
    barrier.subresourceRange = transition.range;
    vkCmdPipelineBarrier(
        commands,
        transition.source_stage,
        transition.target_stage,
        0,
        0,
        nullptr,
        0,
        nullptr,
        1,
        &barrier
    );
}

VulkanTexture::VulkanTexture(std::shared_ptr<const VulkanContext> context, const TextureDesc& desc)
    : m_context(std::move(context)),
      m_desc(desc),
      m_image(CreateImage(*m_context, desc)),
      m_layout(VK_IMAGE_LAYOUT_GENERAL),
      m_holds_texels(false),
      m_view(CreateSampledView(m_context->GetDevice(), m_image.Get(), desc)),
      m_level_views(CreateLevelViews(m_context->GetDevice(), m_image.Get(), desc)),
      m_target_view(CreateTargetView(m_context->GetDevice(), m_image.Get(), desc))
{
}

VulkanTexture::VulkanTexture(
    std::shared_ptr<const VulkanContext> context,
    VkImage image,
    const TextureDesc& desc,
    VkImageLayout layout
)
    : m_context(std::move(context)),
      m_desc(RequireValidDesc(desc)),
      m_image(image, [](VkImage) {}),
      m_layout(layout),
      m_holds_texels(true),
      m_view(CreateSampledView(m_context->GetDevice(), image, desc)),
      m_target_view(CreateTargetView(m_context->GetDevice(), image, desc))
{
}

const TextureDesc& VulkanTexture::GetDesc() const
{
    return m_desc;
}

VkImageView VulkanTexture::GetView() const
{
    if (!m_view)
        throw ArgumentError("Only a texture made for sampling can be sampled");
    return m_view->Get();
}

VkImageView VulkanTexture::GetLevelView(uint32_t level) const
{
    if (m_level_views.empty())
        throw ArgumentError("Kernels write only textures chrono_compute made with storage usage");
    return m_level_views.at(level).Get();
}

VkImageView VulkanTexture::GetTargetView() const
{
    if (!m_target_view)
        throw ArgumentError("Only a color texture made as a render target can be drawn into");
    return m_target_view->Get();
}

VkImageLayout VulkanTexture::GetLayout() const
{
    return m_layout;
}

bool VulkanTexture::CanFilterLinearly() const
{
    VkFormatProperties properties = {};
    vkGetPhysicalDeviceFormatProperties(
        m_context->GetPhysicalDevice(), DescribeVulkanFormat(m_desc.format), &properties
    );
    return (properties.optimalTilingFeatures & VK_FORMAT_FEATURE_SAMPLED_IMAGE_FILTER_LINEAR_BIT) !=
           0;
}

VkImage VulkanTexture::GetHandle() const
{
    return m_image.Get();
}

void VulkanTexture::RecordWrite(VkCommandBuffer commands, const VulkanRegionCopy& copy)
{
    RecordFirstWrite(commands);

    const VkImageSubresourceRange level = DescribeLevel(m_desc, copy.region.level);
    RecordTransition(
        commands,
        {m_image.Get(),
         level,
         m_layout,
         VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
         VK_PIPELINE_STAGE_ALL_COMMANDS_BIT,
         VK_ACCESS_MEMORY_WRITE_BIT,
         VK_PIPELINE_STAGE_TRANSFER_BIT,
         VK_ACCESS_TRANSFER_WRITE_BIT}
    );

    const VkBufferImageCopy region = DescribeRegionCopy(m_desc, copy);
    vkCmdCopyBufferToImage(
        commands, copy.buffer, m_image.Get(), VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, 1, &region
    );

    RecordTransition(
        commands,
        {m_image.Get(),
         level,
         VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
         m_layout,
         VK_PIPELINE_STAGE_TRANSFER_BIT,
         VK_ACCESS_TRANSFER_WRITE_BIT,
         VK_PIPELINE_STAGE_ALL_COMMANDS_BIT,
         VK_ACCESS_MEMORY_READ_BIT | VK_ACCESS_MEMORY_WRITE_BIT}
    );
}

void VulkanTexture::RecordRead(VkCommandBuffer commands, const VulkanRegionCopy& copy) const
{
    const VkImageSubresourceRange level = DescribeLevel(m_desc, copy.region.level);
    RecordTransition(
        commands,
        {m_image.Get(),
         level,
         DescribeCurrentLayout(),
         VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
         VK_PIPELINE_STAGE_ALL_COMMANDS_BIT,
         VK_ACCESS_MEMORY_WRITE_BIT,
         VK_PIPELINE_STAGE_TRANSFER_BIT,
         VK_ACCESS_TRANSFER_READ_BIT}
    );

    const VkBufferImageCopy region = DescribeRegionCopy(m_desc, copy);
    vkCmdCopyImageToBuffer(
        commands, m_image.Get(), VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, copy.buffer, 1, &region
    );

    RecordTransition(
        commands,
        {m_image.Get(),
         level,
         VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
         m_layout,
         VK_PIPELINE_STAGE_TRANSFER_BIT,
         0,
         VK_PIPELINE_STAGE_ALL_COMMANDS_BIT,
         0}
    );
}

void VulkanTexture::RecordBlit(VkCommandBuffer commands, const VulkanBlitTarget& target) const
{
    const VkImageSubresourceRange level = DescribeLevel(m_desc, 0);
    RecordTransition(
        commands,
        {m_image.Get(),
         level,
         DescribeCurrentLayout(),
         VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
         VK_PIPELINE_STAGE_ALL_COMMANDS_BIT,
         VK_ACCESS_MEMORY_WRITE_BIT,
         VK_PIPELINE_STAGE_TRANSFER_BIT,
         VK_ACCESS_TRANSFER_READ_BIT}
    );

    const VkImageSubresourceLayers color = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1};
    VkImageBlit blit = {};
    blit.srcSubresource = color;
    blit.srcOffsets[1] = {
        static_cast<int32_t>(m_desc.width), static_cast<int32_t>(m_desc.height), 1
    };
    blit.dstSubresource = color;
    blit.dstOffsets[1] = {
        static_cast<int32_t>(target.extent.width), static_cast<int32_t>(target.extent.height), 1
    };
    vkCmdBlitImage(
        commands,
        m_image.Get(),
        VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
        target.image,
        VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
        1,
        &blit,
        target.filter
    );

    RecordTransition(
        commands,
        {m_image.Get(),
         level,
         VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
         m_layout,
         VK_PIPELINE_STAGE_TRANSFER_BIT,
         0,
         VK_PIPELINE_STAGE_ALL_COMMANDS_BIT,
         0}
    );
}

void VulkanTexture::RecordCopy(VkCommandBuffer commands, const VulkanTexture& source)
{
    const VkImageSubresourceRange target_levels = DescribeAllLevels();
    const VkImageSubresourceRange source_levels = source.DescribeAllLevels();
    RecordTransition(
        commands,
        {source.GetHandle(),
         source_levels,
         source.DescribeCurrentLayout(),
         VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
         VK_PIPELINE_STAGE_ALL_COMMANDS_BIT,
         VK_ACCESS_MEMORY_WRITE_BIT,
         VK_PIPELINE_STAGE_TRANSFER_BIT,
         VK_ACCESS_TRANSFER_READ_BIT}
    );
    RecordTransition(
        commands,
        {m_image.Get(),
         target_levels,
         VK_IMAGE_LAYOUT_UNDEFINED,
         VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
         VK_PIPELINE_STAGE_ALL_COMMANDS_BIT,
         VK_ACCESS_MEMORY_WRITE_BIT,
         VK_PIPELINE_STAGE_TRANSFER_BIT,
         VK_ACCESS_TRANSFER_WRITE_BIT}
    );

    const std::vector<VkImageCopy> copies = DescribeTextureCopies(m_desc);
    vkCmdCopyImage(
        commands,
        source.GetHandle(),
        VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
        m_image.Get(),
        VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
        static_cast<uint32_t>(copies.size()),
        copies.data()
    );

    RecordTransition(
        commands,
        {source.GetHandle(),
         source_levels,
         VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
         source.m_layout,
         VK_PIPELINE_STAGE_TRANSFER_BIT,
         0,
         VK_PIPELINE_STAGE_ALL_COMMANDS_BIT,
         0}
    );
    RecordTransition(
        commands,
        {m_image.Get(),
         target_levels,
         VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
         m_layout,
         VK_PIPELINE_STAGE_TRANSFER_BIT,
         VK_ACCESS_TRANSFER_WRITE_BIT,
         VK_PIPELINE_STAGE_ALL_COMMANDS_BIT,
         VK_ACCESS_MEMORY_READ_BIT | VK_ACCESS_MEMORY_WRITE_BIT}
    );
    m_holds_texels = true;
}

void VulkanTexture::RecordClear(VkCommandBuffer commands)
{
    const VkImageSubresourceRange levels = DescribeAllLevels();
    RecordTransition(
        commands,
        {m_image.Get(),
         levels,
         VK_IMAGE_LAYOUT_UNDEFINED,
         VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
         VK_PIPELINE_STAGE_ALL_COMMANDS_BIT,
         VK_ACCESS_MEMORY_WRITE_BIT,
         VK_PIPELINE_STAGE_TRANSFER_BIT,
         VK_ACCESS_TRANSFER_WRITE_BIT}
    );

    const VkClearColorValue zero = {};
    vkCmdClearColorImage(
        commands, m_image.Get(), VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, &zero, 1, &levels
    );

    RecordTransition(
        commands,
        {m_image.Get(),
         levels,
         VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
         m_layout,
         VK_PIPELINE_STAGE_TRANSFER_BIT,
         VK_ACCESS_TRANSFER_WRITE_BIT,
         VK_PIPELINE_STAGE_ALL_COMMANDS_BIT,
         VK_ACCESS_MEMORY_READ_BIT | VK_ACCESS_MEMORY_WRITE_BIT}
    );
    m_holds_texels = true;
}

void VulkanTexture::RecordTargetBegin(VkCommandBuffer commands)
{
    RecordTransition(
        commands,
        {m_image.Get(),
         DescribeLevel(m_desc, 0),
         DescribeCurrentLayout(),
         VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL,
         VK_PIPELINE_STAGE_ALL_COMMANDS_BIT,
         VK_ACCESS_MEMORY_WRITE_BIT,
         VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT,
         VK_ACCESS_COLOR_ATTACHMENT_READ_BIT | VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT}
    );
    m_holds_texels = true;
}

void VulkanTexture::RecordTargetEnd(VkCommandBuffer commands) const
{
    RecordTransition(
        commands,
        {m_image.Get(),
         DescribeLevel(m_desc, 0),
         VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL,
         m_layout,
         VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT,
         VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT,
         VK_PIPELINE_STAGE_ALL_COMMANDS_BIT,
         VK_ACCESS_MEMORY_READ_BIT | VK_ACCESS_MEMORY_WRITE_BIT}
    );
}

void VulkanTexture::RecordFirstWrite(VkCommandBuffer commands)
{
    if (m_holds_texels)
        return;

    RecordTransition(
        commands,
        {m_image.Get(),
         DescribeAllLevels(),
         VK_IMAGE_LAYOUT_UNDEFINED,
         m_layout,
         VK_PIPELINE_STAGE_ALL_COMMANDS_BIT,
         0,
         VK_PIPELINE_STAGE_ALL_COMMANDS_BIT,
         VK_ACCESS_MEMORY_READ_BIT | VK_ACCESS_MEMORY_WRITE_BIT}
    );
    m_holds_texels = true;
}

VkImageLayout VulkanTexture::DescribeCurrentLayout() const
{
    return m_holds_texels ? m_layout : VK_IMAGE_LAYOUT_UNDEFINED;
}

VkImageSubresourceRange VulkanTexture::DescribeAllLevels() const
{
    VkImageSubresourceRange levels = DescribeLevel(m_desc, 0);
    levels.levelCount = m_desc.mip_count;
    return levels;
}

}  // namespace chrono_compute

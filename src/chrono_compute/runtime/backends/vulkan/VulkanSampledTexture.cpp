// SPDX-License-Identifier: BSD-3-Clause

#include "chrono_compute/runtime/backends/vulkan/VulkanSampledTexture.h"

#include <utility>

#include "chrono_compute/runtime/backends/vulkan/VulkanTexture.h"

namespace chrono_compute {

namespace {

VkFilter DescribeFilter(TextureFilterMode mode)
{
    return mode == TextureFilterMode::Linear ? VK_FILTER_LINEAR : VK_FILTER_NEAREST;
}

VkSamplerAddressMode DescribeAddressMode(TextureAddressMode mode)
{
    switch (mode)
    {
    case TextureAddressMode::Wrap:
        return VK_SAMPLER_ADDRESS_MODE_REPEAT;
    case TextureAddressMode::Clamp:
        return VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE;
    case TextureAddressMode::Mirror:
        return VK_SAMPLER_ADDRESS_MODE_MIRRORED_REPEAT;
    case TextureAddressMode::Border:
        return VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_BORDER;
    }
    throw ArgumentError("Unknown texture address mode {}", static_cast<int>(mode));
}

VkSampler CreateSampler(VkDevice device, const SamplerDesc& desc)
{
    VkSamplerCreateInfo info = {};
    info.sType = VK_STRUCTURE_TYPE_SAMPLER_CREATE_INFO;
    info.magFilter = DescribeFilter(desc.filter_mode);
    info.minFilter = DescribeFilter(desc.filter_mode);
    info.mipmapMode = desc.mip_filter_mode == TextureFilterMode::Linear
                          ? VK_SAMPLER_MIPMAP_MODE_LINEAR
                          : VK_SAMPLER_MIPMAP_MODE_NEAREST;
    info.addressModeU = DescribeAddressMode(desc.address_modes[0]);
    info.addressModeV = DescribeAddressMode(desc.address_modes[1]);
    info.addressModeW = DescribeAddressMode(desc.address_modes[2]);
    info.maxLod = VK_LOD_CLAMP_NONE;
    info.borderColor = desc.border_texels == BorderTexels::Integer
                           ? VK_BORDER_COLOR_INT_TRANSPARENT_BLACK
                           : VK_BORDER_COLOR_FLOAT_TRANSPARENT_BLACK;

    VkSampler sampler = VK_NULL_HANDLE;
    Check(vkCreateSampler(device, &info, nullptr, &sampler), "Creating a sampler");
    return sampler;
}

VulkanHandle<uint32_t> AddDescriptor(
    const VulkanContext& context,
    const ITexture& texture,
    VkSampler sampler
)
{
    const auto& vulkan_texture = static_cast<const VulkanTexture&>(texture);
    return context.GetDescriptorTable().AddSampledTexture(
        {sampler, vulkan_texture.GetView(), vulkan_texture.GetLayout()}
    );
}

}  // namespace

VulkanSampledTexture::VulkanSampledTexture(
    const VulkanContext& context,
    const ITexture& texture,
    const SamplerDesc& desc,
    std::shared_ptr<const VulkanSampler> sampler
)
    : m_desc(desc),
      m_sampler(std::move(sampler)),
      m_descriptor(AddDescriptor(context, texture, m_sampler->Get()))
{
}

const SamplerDesc& VulkanSampledTexture::GetSamplerDesc() const
{
    return m_desc;
}

uint64_t VulkanSampledTexture::GetHandle() const
{
    return m_descriptor.Get();
}

VulkanSamplerCache::VulkanSamplerCache(std::shared_ptr<const VulkanContext> context)
    : m_context(std::move(context))
{
}

std::shared_ptr<const VulkanSampler> VulkanSamplerCache::FindSampler(const SamplerDesc& desc)
{
    const std::lock_guard<std::mutex> lock(m_mutex);
    std::shared_ptr<const VulkanSampler> sampler = m_samplers[desc].lock();
    if (!sampler)
    {
        const VkDevice device = m_context->GetDevice();
        sampler = std::make_shared<const VulkanSampler>(
            device, CreateSampler(device, desc), vkDestroySampler
        );
        m_samplers[desc] = sampler;
    }
    return sampler;
}

}  // namespace chrono_compute

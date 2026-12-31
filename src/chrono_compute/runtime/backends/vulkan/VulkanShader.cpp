// SPDX-License-Identifier: BSD-3-Clause

#include "chrono_compute/runtime/backends/vulkan/VulkanShader.h"

#include <iterator>
#include <optional>
#include <string>

#include "chrono_compute/runtime/core/DiskCache.h"
#include "chrono_compute/runtime/core/KernelCache.h"
#include "chrono_compute/runtime/types/IndexFault.h"

namespace chrono_compute {

namespace {

VulkanHandle<VkShaderModule> CreateShaderModule(VkDevice device, const KernelCode& code)
{
    VkShaderModuleCreateInfo info = {};
    info.sType = VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO;
    info.codeSize = code.spirv_word_count * sizeof(uint32_t);
    info.pCode = code.spirv;

    VkShaderModule module = VK_NULL_HANDLE;
    Check(vkCreateShaderModule(device, &info, nullptr, &module), "Creating a shader module");
    return {device, module, vkDestroyShaderModule};
}

CacheEntry DescribePipelineEntry(const VulkanContext& context, const VulkanPipelineDesc& desc)
{
    const VkPhysicalDeviceProperties& properties = context.GetProperties();

    ContentHash hash = desc.code_hash;
    hash.Append(properties.pipelineCacheUUID, sizeof(properties.pipelineCacheUUID));
    hash.Append(&properties.vendorID, sizeof(properties.vendorID));
    hash.Append(&properties.deviceID, sizeof(properties.deviceID));
    hash.Append(&properties.driverVersion, sizeof(properties.driverVersion));
    return {desc.name, hash.GetValue()};
}

VulkanHandle<VkPipelineCache> CreatePipelineCache(VkDevice device, const std::string& stored)
{
    VkPipelineCacheCreateInfo info = {};
    info.sType = VK_STRUCTURE_TYPE_PIPELINE_CACHE_CREATE_INFO;
    info.initialDataSize = stored.size();
    info.pInitialData = stored.data();

    VkPipelineCache cache = VK_NULL_HANDLE;
    Check(vkCreatePipelineCache(device, &info, nullptr, &cache), "Creating a pipeline cache");
    return {device, cache, vkDestroyPipelineCache};
}

std::string ReadPipelineCache(VkDevice device, VkPipelineCache cache)
{
    size_t size = 0;
    Check(vkGetPipelineCacheData(device, cache, &size, nullptr), "Sizing a pipeline cache");

    std::string data(size, '\0');
    Check(vkGetPipelineCacheData(device, cache, &size, data.data()), "Reading a pipeline cache");
    data.resize(size);
    return data;
}

void NamePipeline(const VulkanContext& context, VkPipeline pipeline, const char* name)
{
    const std::optional<VulkanDebugFunctions>& debug = context.GetDebugFunctions();
    if (!debug)
        return;

    VkDebugUtilsObjectNameInfoEXT info = {};
    info.sType = VK_STRUCTURE_TYPE_DEBUG_UTILS_OBJECT_NAME_INFO_EXT;
    info.objectType = VK_OBJECT_TYPE_PIPELINE;
    info.objectHandle = reinterpret_cast<uint64_t>(pipeline);
    info.pObjectName = name;
    Check(debug->set_object_name(context.GetDevice(), &info), "Naming a pipeline");
}

}  // namespace

const VkSpecializationMapEntry VulkanShader::specialization_entries[2] = {
    {static_cast<uint32_t>(kernel_hash_constant),
     offsetof(SpecializationValues, kernel_hash),
     sizeof(SpecializationValues::kernel_hash)},
    {texture_paths_constant,
     offsetof(SpecializationValues, texture_paths),
     sizeof(SpecializationValues::texture_paths)},
};

VulkanShader::VulkanShader(VkDevice device, const KernelCode& code, VkShaderStageFlagBits stage)
    : m_module(CreateShaderModule(device, code)),
      m_values{code.hash, code.texture_paths},
      m_specialization{},
      m_stage{}
{
    m_specialization.mapEntryCount = static_cast<uint32_t>(std::size(specialization_entries));
    m_specialization.pMapEntries = specialization_entries;
    m_specialization.dataSize = sizeof(m_values);
    m_specialization.pData = &m_values;

    m_stage.sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
    m_stage.stage = stage;
    m_stage.module = m_module.Get();
    m_stage.pName = code.name;
    m_stage.pSpecializationInfo = &m_specialization;
}

const VkPipelineShaderStageCreateInfo& VulkanShader::GetStage() const
{
    return m_stage;
}

VulkanHandle<VkPipelineLayout> CreatePipelineLayout(
    const VulkanContext& context,
    const KernelCode& code,
    VkShaderStageFlags stages
)
{
    const uint32_t parameter_size = static_cast<uint32_t>(code.parameter_size);
    if (parameter_size > context.GetMaxPushConstantsSize())
        throw UnsupportedError(
            "{} takes {} bytes of parameters but {} allows {}",
            code.name,
            parameter_size,
            context.GetDeviceName(),
            context.GetMaxPushConstantsSize()
        );

    VkPushConstantRange parameters = {};
    parameters.stageFlags = stages;
    parameters.size = parameter_size;

    const VulkanDescriptorTable::SetLayouts set_layouts =
        context.GetDescriptorTable().ListSetLayouts();
    const bool has_parameters = parameter_size > 0;
    VkPipelineLayoutCreateInfo info = {};
    info.sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO;
    info.setLayoutCount = static_cast<uint32_t>(set_layouts.size());
    info.pSetLayouts = set_layouts.data();
    info.pushConstantRangeCount = has_parameters ? 1 : 0;
    info.pPushConstantRanges = &parameters;

    const VkDevice device = context.GetDevice();
    VkPipelineLayout layout = VK_NULL_HANDLE;
    Check(vkCreatePipelineLayout(device, &info, nullptr, &layout), "Creating a pipeline layout");
    return {device, layout, vkDestroyPipelineLayout};
}

VulkanHandle<VkPipeline> CreatePipeline(
    const VulkanContext& context,
    const VulkanPipelineDesc& desc
)
{
    const std::string extension = ".pipeline";
    const DiskCache pipelines(GetKernelCacheDirectory(), GetKernelCacheSizeLimit());
    const CacheEntry entry = DescribePipelineEntry(context, desc);
    const std::optional<std::string> stored = pipelines.Load(entry, extension);

    const VkDevice device = context.GetDevice();
    const VulkanHandle<VkPipelineCache> cache = CreatePipelineCache(device, stored.value_or(""));
    VulkanHandle<VkPipeline> pipeline(device, desc.create(cache.Get()), vkDestroyPipeline);
    NamePipeline(context, pipeline.Get(), desc.name);

    if (stored)
        pipelines.MarkUsed(entry);
    else
        pipelines.Store(entry, {{extension, ReadPipelineCache(device, cache.Get())}});
    return pipeline;
}

}  // namespace chrono_compute

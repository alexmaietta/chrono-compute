// SPDX-License-Identifier: BSD-3-Clause
#include <algorithm>
#include <cstring>
#include <iterator>
#include <string>
#include <string_view>
#include <vector>

#include <fmt/format.h>
#include <fmt/ranges.h>
#include <spirv/unified1/spirv.hpp11>

#include "chrono_compute/device/backends/vulkan/device.h"
#include "chrono_compute/util/error.h"

namespace chrono_compute::device::backends::vulkan {
namespace {

constexpr size_t kHeaderWords = 5;
constexpr uint32_t kPushAlignment = 4;

using Supports = bool (*)(const Context&);

struct CapabilityRule {
    spv::Capability capability;
    std::string_view name;
    Supports supported = nullptr;
};

struct FloatModeRule {
    spv::ExecutionMode mode;
    uint32_t width = 0;
    std::string_view name;
    Supports supported = nullptr;
};

template <VkSubgroupFeatureFlags Operations> bool SupportsSubgroups(const Context& context) {
    const VkPhysicalDeviceVulkan11Properties& subgroups = context.properties.v11;
    return (subgroups.subgroupSupportedStages & VK_SHADER_STAGE_COMPUTE_BIT) != 0 &&
           (subgroups.subgroupSupportedOperations & Operations) == Operations;
}

constexpr CapabilityRule kCapabilities[] = {
    {spv::Capability::Float16, "16-bit floats",
     [](const Context& c) { return c.features.v12.shaderFloat16 != VK_FALSE; }},
    {spv::Capability::Float64, "64-bit floats",
     [](const Context& c) { return c.features.base.features.shaderFloat64 != VK_FALSE; }},
    {spv::Capability::Int64Atomics, "64-bit integer atomics",
     [](const Context& c) { return c.features.v12.shaderBufferInt64Atomics != VK_FALSE; }},
    {spv::Capability::Int16, "16-bit integers",
     [](const Context& c) { return c.features.base.features.shaderInt16 != VK_FALSE; }},
    {spv::Capability::Int8, "8-bit integers",
     [](const Context& c) { return c.features.v12.shaderInt8 != VK_FALSE; }},
    {spv::Capability::GroupNonUniform, "subgroups",
     &SupportsSubgroups<VK_SUBGROUP_FEATURE_BASIC_BIT>},
    {spv::Capability::GroupNonUniformVote, "subgroup votes",
     &SupportsSubgroups<VK_SUBGROUP_FEATURE_VOTE_BIT>},
    {spv::Capability::GroupNonUniformArithmetic, "subgroup arithmetic",
     &SupportsSubgroups<VK_SUBGROUP_FEATURE_ARITHMETIC_BIT>},
    {spv::Capability::GroupNonUniformBallot, "subgroup ballots",
     &SupportsSubgroups<VK_SUBGROUP_FEATURE_BALLOT_BIT>},
    {spv::Capability::GroupNonUniformShuffle, "subgroup shuffles",
     &SupportsSubgroups<VK_SUBGROUP_FEATURE_SHUFFLE_BIT>},
    {spv::Capability::GroupNonUniformShuffleRelative, "relative subgroup shuffles",
     &SupportsSubgroups<VK_SUBGROUP_FEATURE_SHUFFLE_RELATIVE_BIT>},
    {spv::Capability::GroupNonUniformClustered, "clustered subgroup operations",
     &SupportsSubgroups<VK_SUBGROUP_FEATURE_CLUSTERED_BIT>},
    {spv::Capability::GroupNonUniformQuad, "subgroup quads",
     &SupportsSubgroups<VK_SUBGROUP_FEATURE_QUAD_BIT>},
    {spv::Capability::StorageBuffer16BitAccess, "16-bit storage",
     [](const Context& c) { return c.features.v11.storageBuffer16BitAccess != VK_FALSE; }},
    {spv::Capability::StorageBuffer8BitAccess, "8-bit storage",
     [](const Context& c) { return c.features.v12.storageBuffer8BitAccess != VK_FALSE; }},
    {spv::Capability::AtomicFloat32AddEXT, "32-bit float atomic adds",
     [](const Context& c) {
         return c.features.atomicFloat.shaderBufferFloat32AtomicAdd != VK_FALSE;
     }},
    {spv::Capability::AtomicFloat64AddEXT, "64-bit float atomic adds",
     [](const Context& c) {
         return c.features.atomicFloat.shaderBufferFloat64AtomicAdd != VK_FALSE;
     }},
};

constexpr FloatModeRule kFloatModes[] = {
    {spv::ExecutionMode::DenormPreserve, 16, "preserved 16-bit denormals",
     [](const Context& c) { return c.properties.v12.shaderDenormPreserveFloat16 != VK_FALSE; }},
    {spv::ExecutionMode::DenormPreserve, 32, "preserved 32-bit denormals",
     [](const Context& c) { return c.properties.v12.shaderDenormPreserveFloat32 != VK_FALSE; }},
    {spv::ExecutionMode::DenormPreserve, 64, "preserved 64-bit denormals",
     [](const Context& c) { return c.properties.v12.shaderDenormPreserveFloat64 != VK_FALSE; }},
    {spv::ExecutionMode::DenormFlushToZero, 16, "flushed 16-bit denormals",
     [](const Context& c) { return c.properties.v12.shaderDenormFlushToZeroFloat16 != VK_FALSE; }},
    {spv::ExecutionMode::DenormFlushToZero, 32, "flushed 32-bit denormals",
     [](const Context& c) { return c.properties.v12.shaderDenormFlushToZeroFloat32 != VK_FALSE; }},
    {spv::ExecutionMode::DenormFlushToZero, 64, "flushed 64-bit denormals",
     [](const Context& c) { return c.properties.v12.shaderDenormFlushToZeroFloat64 != VK_FALSE; }},
    {spv::ExecutionMode::SignedZeroInfNanPreserve, 16,
     "preserved 16-bit signed zeros, infinities and NaNs",
     [](const Context& c) {
         return c.properties.v12.shaderSignedZeroInfNanPreserveFloat16 != VK_FALSE;
     }},
    {spv::ExecutionMode::SignedZeroInfNanPreserve, 32,
     "preserved 32-bit signed zeros, infinities and NaNs",
     [](const Context& c) {
         return c.properties.v12.shaderSignedZeroInfNanPreserveFloat32 != VK_FALSE;
     }},
    {spv::ExecutionMode::SignedZeroInfNanPreserve, 64,
     "preserved 64-bit signed zeros, infinities and NaNs",
     [](const Context& c) {
         return c.properties.v12.shaderSignedZeroInfNanPreserveFloat64 != VK_FALSE;
     }},
    {spv::ExecutionMode::RoundingModeRTE, 16, "16-bit round to nearest even",
     [](const Context& c) { return c.properties.v12.shaderRoundingModeRTEFloat16 != VK_FALSE; }},
    {spv::ExecutionMode::RoundingModeRTE, 32, "32-bit round to nearest even",
     [](const Context& c) { return c.properties.v12.shaderRoundingModeRTEFloat32 != VK_FALSE; }},
    {spv::ExecutionMode::RoundingModeRTE, 64, "64-bit round to nearest even",
     [](const Context& c) { return c.properties.v12.shaderRoundingModeRTEFloat64 != VK_FALSE; }},
    {spv::ExecutionMode::RoundingModeRTZ, 16, "16-bit round toward zero",
     [](const Context& c) { return c.properties.v12.shaderRoundingModeRTZFloat16 != VK_FALSE; }},
    {spv::ExecutionMode::RoundingModeRTZ, 32, "32-bit round toward zero",
     [](const Context& c) { return c.properties.v12.shaderRoundingModeRTZFloat32 != VK_FALSE; }},
    {spv::ExecutionMode::RoundingModeRTZ, 64, "64-bit round toward zero",
     [](const Context& c) { return c.properties.v12.shaderRoundingModeRTZFloat64 != VK_FALSE; }},
};

std::vector<uint32_t> DecodeSpirv(const EmbeddedCode& code, const EntryPointInfo& entry) {
    std::vector<uint32_t> words(code.bytes.size() / sizeof(uint32_t));
    std::memcpy(words.data(), code.bytes.data(), words.size() * sizeof(uint32_t));
    const bool wellFormed = code.bytes.size() % sizeof(uint32_t) == 0 &&
                            words.size() > kHeaderWords && words.front() == spv::MagicNumber;
    if (!wellFormed) {
        throw util::Error(fmt::format("kernel {} of module {} has malformed SPIR-V", entry.Name(),
                                      entry.Module().name));
    }
    return words;
}

std::vector<std::string_view> FindMissingSupport(const Context& context,
                                                 const std::vector<uint32_t>& words) {
    std::vector<std::string_view> missing;
    const auto require = [&](std::string_view name, Supports supported) {
        const bool listed = std::find(missing.begin(), missing.end(), name) != missing.end();
        if (!supported(context) && !listed) {
            missing.push_back(name);
        }
    };

    for (size_t at = kHeaderWords; at < words.size();) {
        const auto opcode = spv::Op(words[at] & spv::OpCodeMask);
        const size_t count = std::max<size_t>(words[at] >> spv::WordCountShift, 1);
        const uint32_t* operands = words.data() + at + 1;
        const size_t operandCount = std::min(count, words.size() - at) - 1;
        at += count;

        if (opcode == spv::Op::OpCapability && operandCount >= 1) {
            for (const CapabilityRule& rule : kCapabilities) {
                if (rule.capability == spv::Capability(operands[0])) {
                    require(rule.name, rule.supported);
                }
            }
        }
        if (opcode == spv::Op::OpExecutionMode && operandCount >= 3) {
            for (const FloatModeRule& rule : kFloatModes) {
                if (rule.mode == spv::ExecutionMode(operands[1]) && rule.width == operands[2]) {
                    require(rule.name, rule.supported);
                }
            }
        }
    }
    return missing;
}

uint32_t CountPushBytes(const Context& context, const EntryPointInfo& entry) {
    const size_t pushBytes =
        (entry.PassedBytes() + kPushAlignment - 1) / kPushAlignment * kPushAlignment;
    const uint32_t limit = context.properties.base.properties.limits.maxPushConstantsSize;
    if (pushBytes > limit) {
        throw util::UnsupportedError(
            fmt::format("kernel {} takes {} bytes of params, more than the {} this Vulkan device "
                        "pushes",
                        entry.Name(), entry.ParamBytes(), limit));
    }
    return uint32_t(pushBytes);
}

VkPipeline CreatePipeline(const Context& context, const std::vector<uint32_t>& words,
                          const EntryPointInfo& entry) {
    VkShaderModuleCreateInfo moduleInfo{VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO};
    moduleInfo.codeSize = words.size() * sizeof(uint32_t);
    moduleInfo.pCode = words.data();
    VkShaderModule module = VK_NULL_HANDLE;
    context.Check(context.vk.vkCreateShaderModule(context.device, &moduleInfo, nullptr, &module),
                  "vkCreateShaderModule");

    const std::string name(entry.Name());
    VkComputePipelineCreateInfo info{VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO};
    info.flags = VK_PIPELINE_CREATE_DISPATCH_BASE_BIT;
    info.stage.sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
    info.stage.stage = VK_SHADER_STAGE_COMPUTE_BIT;
    info.stage.module = module;
    info.stage.pName = name.c_str();
    info.layout = context.layout;
    VkPipeline pipeline = VK_NULL_HANDLE;
    const VkResult result = context.vk.vkCreateComputePipelines(context.device, VK_NULL_HANDLE, 1,
                                                                &info, nullptr, &pipeline);
    context.vk.vkDestroyShaderModule(context.device, module, nullptr);
    context.Check(result, "vkCreateComputePipelines");
    return pipeline;
}

} // namespace

std::shared_ptr<const BackendKernel> CompileKernel(const Context& context, const EmbeddedCode& code,
                                                   const EntryPointInfo& entry) {
    const std::vector<uint32_t> words = DecodeSpirv(code, entry);
    const std::vector<std::string_view> missing = FindMissingSupport(context, words);
    if (!missing.empty()) {
        throw util::UnsupportedError(fmt::format("kernel {} of module {} needs {}, which this "
                                                 "Vulkan device lacks",
                                                 entry.Name(), entry.Module().name,
                                                 fmt::join(missing, ", ")));
    }
    const uint32_t pushBytes = CountPushBytes(context, entry);

    return std::make_shared<VulkanKernel>(context, CreatePipeline(context, words, entry),
                                          pushBytes);
}

} // namespace chrono_compute::device::backends::vulkan

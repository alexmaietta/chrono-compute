// SPDX-License-Identifier: BSD-3-Clause
#include "targets.h"

#include <algorithm>

namespace chrono_compute::device::kernel_compiler {
namespace {

using Option = slang::CompilerOptionName;

constexpr const char* kSpirvDefines[] = {"CHRONO_COMPUTE_TARGET_SPIRV"};
constexpr const char* kCudaDefines[] = {"CHRONO_COMPUTE_TARGET_CUDA"};
constexpr const char* kHipDefines[] = {"CHRONO_COMPUTE_TARGET_CUDA", "CHRONO_COMPUTE_TARGET_HIP"};
constexpr const char* kMetalDefines[] = {"CHRONO_COMPUTE_TARGET_METAL"};
constexpr const char* kWgslDefines[] = {"CHRONO_COMPUTE_TARGET_WGSL"};
constexpr const char* kCpuDefines[] = {"CHRONO_COMPUTE_TARGET_CPU"};

constexpr const char* kSpirvCapabilities[] = {"spvGroupNonUniform", "spvGroupNonUniformBallot",
                                              "spvGroupNonUniformShuffle",
                                              "spvGroupNonUniformArithmetic"};
constexpr util::Span<const char* const> kNoCapabilities;

constexpr SlangOption kSpirvOptions[] = {
    {Option::GLSLForceScalarLayout, 1},
    {Option::VulkanUseEntryPointName, 1},
};
constexpr SlangOption kSpirvCrossBackendOptions[] = {
    {Option::DenormalModeFp32, SLANG_FP_DENORM_MODE_PRESERVE},
};

constexpr util::Span<const SlangOption> kNoOptions;

constexpr TargetProfile kTargets[] = {
    {KernelTarget::Spirv, "spirv", "Spirv", SLANG_SPIRV, "spirv_1_6", kSpirvCapabilities, "",
     kSpirvDefines, kSpirvOptions, kSpirvCrossBackendOptions, CodeUnit::Module, Payload::Bytes,
     CppLayout::Matches},
    {KernelTarget::Cuda, "cuda", "Cuda", SLANG_CUDA_SOURCE, nullptr, kNoCapabilities,
     "#include \"slang-cuda-prelude.h\"\n", kCudaDefines, kNoOptions, kNoOptions, CodeUnit::Module,
     Payload::Bytes, CppLayout::Matches},
    {KernelTarget::Hip, "hip", "Hip", SLANG_CUDA_SOURCE, nullptr, kNoCapabilities,
     "#include \"chrono-compute-hip-prelude.h\"\n", kHipDefines, kNoOptions, kNoOptions,
     CodeUnit::Module, Payload::Bytes, CppLayout::Matches},
    {KernelTarget::Metal, "metal", "Metal", SLANG_METAL, nullptr, kNoCapabilities, "",
     kMetalDefines, kNoOptions, kNoOptions, CodeUnit::Entry, Payload::Bytes, CppLayout::Matches},
    {KernelTarget::Wgsl, "wgsl", "Wgsl", SLANG_WGSL, nullptr, kNoCapabilities, "", kWgslDefines,
     kNoOptions, kNoOptions, CodeUnit::Entry, Payload::Bytes, CppLayout::Differs},
    {KernelTarget::Cpu, "cpu", "Cpu", SLANG_CPP_SOURCE, nullptr, kNoCapabilities, "", kCpuDefines,
     kNoOptions, kNoOptions, CodeUnit::Entry, Payload::HostCode, CppLayout::Matches},
};

constexpr std::string_view kDeterminismEnumerators[] = {"None", "RunToRun", "CrossBackend"};

} // namespace

const TargetProfile& DescribeTarget(KernelTarget target) {
    return *std::find_if(std::begin(kTargets), std::end(kTargets),
                         [&](const TargetProfile& profile) { return profile.target == target; });
}

std::optional<KernelTarget> FindTarget(std::string_view name) {
    const auto found =
        std::find_if(std::begin(kTargets), std::end(kTargets),
                     [&](const TargetProfile& profile) { return profile.name == name; });
    if (found == std::end(kTargets)) {
        return std::nullopt;
    }
    return found->target;
}

util::Span<const TargetProfile> ListTargets() {
    return kTargets;
}

std::string_view DeterminismEnumerator(Determinism level) {
    return kDeterminismEnumerators[size_t(level)];
}

std::optional<Determinism> FindDeterminism(std::string_view name) {
    const auto found =
        std::find(std::begin(kDeterminismEnumerators), std::end(kDeterminismEnumerators), name);
    if (found == std::end(kDeterminismEnumerators)) {
        return std::nullopt;
    }
    return Determinism(found - std::begin(kDeterminismEnumerators));
}

util::Span<const std::string_view> ListDeterminismEnumerators() {
    return kDeterminismEnumerators;
}

} // namespace chrono_compute::device::kernel_compiler

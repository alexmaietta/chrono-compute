// SPDX-License-Identifier: BSD-3-Clause
#include "targets.h"

#include <algorithm>
#include <iterator>

namespace chrono_compute::device::kernel_compiler {
namespace {

constexpr TargetTraits kTargets[] = {
    {KernelTarget::Spirv, "spirv", "Spirv", "CHRONO_COMPUTE_TARGET_SPIRV", SLANG_SPIRV, "spirv_1_6",
     false, true, true, false},
    {KernelTarget::Cuda, "cuda", "Cuda", "CHRONO_COMPUTE_TARGET_CUDA", SLANG_CUDA_SOURCE, nullptr,
     false, true, false, false},
    {KernelTarget::Metal, "metal", "Metal", "CHRONO_COMPUTE_TARGET_METAL", SLANG_METAL, nullptr,
     true, true, false, false},
    {KernelTarget::Wgsl, "wgsl", "Wgsl", "CHRONO_COMPUTE_TARGET_WGSL", SLANG_WGSL, nullptr, true,
     false, false, false},
    {KernelTarget::Cpu, "cpu", "Cpu", "CHRONO_COMPUTE_TARGET_CPU", SLANG_CPP_SOURCE, nullptr, true,
     true, false, true},
};

constexpr std::string_view kDeterminismEnumerators[] = {"None", "RunToRun", "CrossBackend"};

} // namespace

const TargetTraits& DescribeTarget(KernelTarget target) {
    return *std::find_if(std::begin(kTargets), std::end(kTargets),
                         [&](const TargetTraits& traits) { return traits.target == target; });
}

std::optional<KernelTarget> FindTarget(std::string_view name) {
    const auto found =
        std::find_if(std::begin(kTargets), std::end(kTargets),
                     [&](const TargetTraits& traits) { return traits.name == name; });
    if (found == std::end(kTargets)) {
        return std::nullopt;
    }
    return found->target;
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

} // namespace chrono_compute::device::kernel_compiler

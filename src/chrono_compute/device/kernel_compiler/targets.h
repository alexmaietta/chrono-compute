// SPDX-License-Identifier: BSD-3-Clause
#pragma once

#include <optional>
#include <string_view>

#include <slang.h>

#include "chrono_compute/device/programs/entry_point.h"

namespace chrono_compute::device::kernel_compiler {

struct TargetTraits {
    KernelTarget target;
    std::string_view name;
    std::string_view enumerator;
    const char* define;
    SlangCompileTarget format;
    const char* profile;
    bool compilesPerEntry;
    bool sharesHostLayout;
    bool usesVulkanLayout;
    bool runsOnHost;
};

const TargetTraits& DescribeTarget(KernelTarget target);

std::optional<KernelTarget> FindTarget(std::string_view name);

std::string_view DeterminismEnumerator(Determinism level);

std::optional<Determinism> FindDeterminism(std::string_view name);

} // namespace chrono_compute::device::kernel_compiler

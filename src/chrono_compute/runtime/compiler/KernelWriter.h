// SPDX-License-Identifier: BSD-3-Clause

#pragma once

#include <filesystem>
#include <string>
#include <vector>

#include "chrono_compute/runtime/compiler/CompiledModule.h"

namespace chrono_compute {

struct KernelHeaderOptions {
    std::string name_space;
    std::string stem;
    std::vector<std::filesystem::path> include_directories;
};

std::string MakeKernelHeader(
    const SpecializableModule& specializable,
    const KernelHeaderOptions& options
);
std::string MakeKernelSource(
    const SpecializableModule& specializable,
    const KernelHeaderOptions& options,
    const std::filesystem::path& header
);
std::string MakeDependencyFile(
    const std::filesystem::path& output,
    const std::vector<std::filesystem::path>& dependencies
);

}  // namespace chrono_compute

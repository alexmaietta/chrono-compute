// SPDX-License-Identifier: BSD-3-Clause
#pragma once

#include <cstddef>
#include <filesystem>
#include <set>
#include <string>
#include <vector>

#include "chrono_compute/device/programs/entry_point.h"
#include "request.h"

namespace chrono_compute::device::kernel_compiler {

struct CompiledCode {
    KernelTarget target;
    Determinism level;
    std::string entry;
    std::string bytes;
    std::string reflection;
};

struct LayoutSize {
    KernelTarget target;
    size_t bytes;
};

struct EntryParams {
    std::string entry;
    std::string type;
    std::vector<LayoutSize> sizes;
};

struct CompiledModule {
    std::vector<CompiledCode> codes;
    std::vector<EntryParams> entries;
    std::set<std::filesystem::path> dependencies;
};

CompiledModule CompileModule(const Request& request);

} // namespace chrono_compute::device::kernel_compiler

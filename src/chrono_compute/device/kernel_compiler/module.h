// SPDX-License-Identifier: BSD-3-Clause
#pragma once

#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <optional>
#include <set>
#include <string>
#include <vector>

#include "chrono_compute/device/programs/entry_point.h"

namespace chrono_compute::device::kernel_compiler {

struct ParamsField {
    std::string name;
    uint32_t offset = 0;
};

struct ParamsLayout {
    size_t bytes = 0;
    std::vector<ParamsField> fields;
    std::vector<uint32_t> pointerOffsets;
};

struct ReflectedParams {
    std::string type;
    ParamsLayout layout;
    ParamsPassing passing = ParamsPassing::ByValue;
};

struct ReflectedEntry {
    std::string name;
    Size3 groupSize;
    std::optional<ReflectedParams> params;
};

struct CompiledCode {
    KernelTarget target = KernelTarget::Spirv;
    Determinism level = Determinism::None;
    std::string bytes;
    std::vector<ReflectedEntry> entries;
};

struct CompiledModule {
    std::vector<CompiledCode> codes;
    std::set<std::filesystem::path> dependencies;
};

struct KernelEntry {
    std::string name;
    Size3 groupSize;
    std::optional<std::string> paramsType;
    std::optional<ParamsLayout> layout;
    ParamsPassing passing = ParamsPassing::ByValue;
};

} // namespace chrono_compute::device::kernel_compiler

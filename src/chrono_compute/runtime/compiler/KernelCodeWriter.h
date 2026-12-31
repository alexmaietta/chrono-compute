// SPDX-License-Identifier: BSD-3-Clause

#pragma once

#include <cstdint>
#include <optional>
#include <sstream>
#include <string>

#include "chrono_compute/runtime/compiler/CompiledModule.h"

namespace chrono_compute {

inline constexpr const char* no_cpu_runner = "nullptr";

struct CodeNames {
    std::string cuda;
    std::string printf_formats;
};

struct BlockLayout {
    std::string size;
    std::string offsets;
};

struct IrModules {
    std::string forward;
    std::string backward;
    std::string deterministic;
    std::string deterministic_backward;
};

void AddSpirv(std::ostringstream& text, const CompiledKernel& kernel);
void AddMetalCode(std::ostringstream& text, const CompiledKernel& kernel);
std::string AddCpuDeclaration(
    std::ostringstream& text,
    const CompiledModule& module,
    const CompiledKernel& kernel
);
CodeNames AddCode(std::ostringstream& text, const CompiledModule& module, const std::string& stem);
std::string DescribeCode(
    const CompiledKernel& kernel,
    const BlockLayout& layout,
    const CodeNames& names,
    const std::string& cpu_runner
);
std::string AddVariant(std::ostringstream& text, const std::optional<CompiledModule>& variant);
std::string DescribeGenericCode(
    const std::string& name,
    const std::string& ir_module,
    uint64_t signature
);
IrModules AddIrModules(
    std::ostringstream& text,
    const SpecializableModule& specializable,
    const std::string& stem
);
std::string DescribeGenericVariant(
    const std::optional<GenericVariant>& variant,
    const std::string& ir_module
);

}  // namespace chrono_compute

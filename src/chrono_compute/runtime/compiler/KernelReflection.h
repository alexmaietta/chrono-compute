// SPDX-License-Identifier: BSD-3-Clause

#pragma once

#include <cstdint>
#include <optional>
#include <string>
#include <vector>

#include <slang.h>

#include "chrono_compute/runtime/compiler/CompiledModule.h"

namespace chrono_compute {

struct ModuleReflection {
    std::vector<CompiledKernel> kernels;
    std::vector<CompiledKernel> shaders;
    std::vector<StructLayout> structs;
};

struct MetalReflection {
    uint32_t parameter_slot;
    std::vector<ParameterRange> parameter_ranges;
};

std::optional<DataType> DescribeMathElement(slang::TypeLayoutReflection& type);
bool RunsOnGraphicsQueue(slang::EntryPointReflection& entry);
ModuleReflection ReflectModule(slang::ProgramLayout& program);
MetalReflection ReflectMetalKernel(slang::ProgramLayout& program);
std::vector<GenericKernelSignature> ReflectGenericKernels(slang::ProgramLayout& program);
TypeParameters ReflectTypeParameters(slang::ProgramLayout& program, const std::string& kernel);
uint64_t HashSignature(const CompiledKernel& kernel);

}  // namespace chrono_compute

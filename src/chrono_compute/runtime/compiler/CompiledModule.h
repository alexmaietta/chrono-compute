// SPDX-License-Identifier: BSD-3-Clause

#pragma once

#include <array>
#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <functional>
#include <optional>
#include <string>
#include <vector>

#include "chrono_compute/runtime/backends/KernelCode.h"
#include "chrono_compute/runtime/types/KernelParameter.h"

namespace chrono_compute {

struct CompiledField {
    std::string name;
    size_t offset;
    size_t size;
    std::optional<DataType> dtype;
    std::string struct_name;
    bool points_to_resources = false;
};

struct StructLayout {
    std::string name;
    std::string cpp_name;
    size_t stride;
    std::vector<CompiledField> fields;
    bool holds_resources = false;
};

struct CompiledParameter {
    KernelParameter signature;
    std::string cpp_type;
    std::string element_struct;
    bool holds_resources = false;
};

struct EntryParameter {
    std::string name;
    std::string slang_type;
    std::string semantic;
};

struct TypeParameters {
    std::string declaration;
    std::string arguments;
};

struct ParameterRange {
    size_t offset;
    size_t size;
};

struct MetalProgram {
    std::string source;
    std::string diagnostics;
    uint32_t parameter_slot = 0;
    std::vector<ParameterMove> parameter_moves;
};

struct CompiledKernel {
    std::string name;
    std::array<uint32_t, 3> block_shape;
    size_t parameter_size;
    std::vector<size_t> parameter_offsets;
    uint64_t hash;
    uint32_t max_registers;
    std::vector<CompiledParameter> parameters;
    bool is_differentiable;
    std::vector<EntryParameter> entry_parameters;
    std::vector<ParameterRange> parameter_ranges = {};
    std::vector<uint32_t> spirv = {};
    bool uses_reports = false;
    MetalProgram metal = {};
    TypeParameters type_parameters = {};
};

struct GenericParameter {
    std::string name;
    ParameterKind kind;
    std::string type_parameter;
};

struct GenericKernelSignature {
    std::string name;
    std::array<uint32_t, 3> block_shape;
    std::vector<std::string> type_parameters;
    std::vector<GenericParameter> parameters;
};

struct CompiledPrintfFormats {
    std::vector<uint32_t> hashes;
    std::string terminated_texts;
};

struct CompiledModule {
    std::string cuda_source;
    std::string cuda_diagnostics;
    std::vector<CompiledKernel> kernels;
    std::vector<CompiledKernel> shaders;
    std::vector<GenericKernelSignature> generic_kernels;
    std::string ir;
    std::vector<StructLayout> structs;
    std::vector<std::filesystem::path> dependencies;
    CompiledPrintfFormats printf_formats;
};

struct CompiledVariants {
    std::optional<CompiledModule> backward;
    std::optional<CompiledModule> deterministic;
    std::optional<CompiledModule> deterministic_backward;

    std::vector<std::reference_wrapper<const CompiledModule>> List() const
    {
        std::vector<std::reference_wrapper<const CompiledModule>> modules;
        for (const auto* variant : {&backward, &deterministic, &deterministic_backward})
        {
            if (*variant)
                modules.push_back(**variant);
        }
        return modules;
    }
};

struct GenericVariant {
    std::string name;
    uint64_t signature;
};

struct GenericVariants {
    std::optional<GenericVariant> backward;
    std::optional<GenericVariant> deterministic;
    std::optional<GenericVariant> deterministic_backward;
};

struct VariantIr {
    std::string backward;
    std::string deterministic;
    std::string deterministic_backward;
};

struct SpecializableModule {
    CompiledModule module;
    std::vector<CompiledVariants> variants;
    std::vector<CompiledKernel> generic_layouts;
    std::vector<GenericVariants> generic_variants;
    VariantIr variant_ir;
    std::vector<std::filesystem::path> variant_dependencies;
};

}  // namespace chrono_compute

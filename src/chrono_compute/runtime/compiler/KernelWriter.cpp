// SPDX-License-Identifier: BSD-3-Clause

#include "chrono_compute/runtime/compiler/KernelWriter.h"

#include <algorithm>
#include <cctype>
#include <optional>
#include <set>
#include <sstream>

#include "chrono_compute/runtime/backends/cpu/CpuSource.h"
#include "chrono_compute/runtime/compiler/KernelCodeWriter.h"
#include "chrono_compute/runtime/compiler/KernelReflection.h"

namespace chrono_compute {

namespace {

std::optional<std::filesystem::path> MakeIncludePath(
    const std::filesystem::path& file,
    const std::vector<std::filesystem::path>& include_directories
)
{
    std::optional<std::filesystem::path> shortest;
    for (const std::filesystem::path& directory : include_directories)
    {
        const std::filesystem::path relative =
            file.lexically_relative(std::filesystem::weakly_canonical(directory));
        const bool is_inside = !relative.empty() && *relative.begin() != "..";
        const bool is_shorter = !shortest || relative.native().size() < shortest->native().size();
        if (is_inside && is_shorter)
            shortest = relative;
    }
    return shortest;
}

void AddIncludes(
    std::ostringstream& text,
    const std::vector<std::filesystem::path>& dependencies,
    const KernelHeaderOptions& options,
    const std::vector<std::string>& kernel_headers
)
{
    std::set<std::string> includes(kernel_headers.begin(), kernel_headers.end());
    includes.insert("chrono_compute/runtime/types/DevicePointer.h");
    for (const std::filesystem::path& dependency : dependencies)
    {
        if (dependency.extension() != ".h")
            continue;

        const std::filesystem::path file = std::filesystem::weakly_canonical(dependency);
        const std::optional<std::filesystem::path> path =
            MakeIncludePath(file, options.include_directories);
        if (path)
            includes.insert(path->generic_u8string());
    }

    text << "#pragma once\n\n#include <cstddef>\n#include <cstdint>\n#include <iterator>\n#include "
            "<optional>\n#include <tuple>\n\n";
    for (const std::string& include : includes)
        text << "#include \"" << include << "\"\n";
}

void AddLayoutCheck(
    std::ostringstream& text,
    const std::string& expression,
    size_t value,
    const std::string& subject
)
{
    text << "static_assert(" << expression << " == " << value << ", \"" << subject
         << " differs from its Slang layout\");\n";
}

void AddStructChecks(std::ostringstream& text, const StructLayout& layout)
{
    text << "\n";
    AddLayoutCheck(text, "sizeof(" + layout.cpp_name + ")", layout.stride, layout.cpp_name);
    for (const CompiledField& field : layout.fields)
    {
        const std::string member = layout.cpp_name + "::" + field.name;
        AddLayoutCheck(
            text, "offsetof(" + layout.cpp_name + ", " + field.name + ")", field.offset, member
        );
        AddLayoutCheck(text, "sizeof(" + member + ")", field.size, member);
    }
}

std::string MakeStructGuard(const StructLayout& layout)
{
    std::string guard = "CHRONO_COMPUTE_ARGUMENTS" + layout.cpp_name;
    const auto is_separator = [](unsigned char character) { return !std::isalnum(character); };
    std::replace_if(guard.begin(), guard.end(), is_separator, '_');
    return guard;
}

void AddStructArguments(std::ostringstream& text, const StructLayout& layout)
{
    std::string names;
    std::string assignments;
    text << "\n#ifndef " << MakeStructGuard(layout) << "\n#define " << MakeStructGuard(layout)
         << "\nnamespace chrono_compute {\n\ntemplate <>\nstruct StructArguments<"
         << layout.cpp_name << "> {\n";
    for (const CompiledField& field : layout.fields)
    {
        const char* const owner = field.points_to_resources ? "HoldingArgument" : "LaunchArgument";
        text << "    " << owner << "<decltype(" << layout.cpp_name << "::" << field.name << ")> "
             << field.name << ";\n";
        names += (names.empty() ? "" : ", ") + field.name;
        assignments += "        AssignField(view." + field.name + ", " + field.name + ");\n";
    }
    text << "\n    auto Tie() const { return std::tie(" << names << "); }\n\n    operator "
         << layout.cpp_name << "() const\n    {\n        " << layout.cpp_name << " view = {};\n"
         << assignments << "        return view;\n    }\n};\n\n"
         << "template <>\nstruct LaunchArgumentType<" << layout.cpp_name
         << "> {\n    using Type = StructArguments<" << layout.cpp_name
         << ">;\n};\n\n}  // namespace chrono_compute\n#endif\n";
}

void AddParameters(std::ostringstream& text, const CompiledKernel& kernel)
{
    const std::string parameters = kernel.name + "Parameters";

    text << "\nstruct " << parameters << " {\n";
    for (const CompiledParameter& parameter : kernel.parameters)
        text << "    " << parameter.cpp_type << " " << parameter.signature.name << ";\n";
    text << "};\n";

    if (!kernel.parameters.empty())
        text << "\n";
    for (const CompiledParameter& parameter : kernel.parameters)
    {
        const std::string& name = parameter.signature.name;
        AddLayoutCheck(
            text,
            "offsetof(" + parameters + ", " + name + ")",
            parameter.signature.offset,
            parameters + "::" + name
        );
    }
}

void AddParameterOffsets(std::ostringstream& text, const CompiledKernel& kernel)
{
    if (kernel.parameters.empty())
        return;

    text << "\ninline constexpr size_t " << kernel.name << "Offsets[] = {\n";
    for (const CompiledParameter& parameter : kernel.parameters)
        text << "    offsetof(" << kernel.name << "Parameters, " << parameter.signature.name
             << "),\n";
    text << "};\n";
}

const char* NameParameterKind(ParameterKind kind)
{
    switch (kind)
    {
    case ParameterKind::Pointer:
        return "Pointer";
    case ParameterKind::Array:
        return "Array";
    case ParameterKind::GradArray:
        return "GradArray";
    case ParameterKind::IndexedArray:
        return "IndexedArray";
    case ParameterKind::AppendArray:
        return "AppendArray";
    case ParameterKind::Texture1D:
        return "Texture1D";
    case ParameterKind::Texture2D:
        return "Texture2D";
    case ParameterKind::Texture3D:
        return "Texture3D";
    case ParameterKind::TextureCube:
        return "TextureCube";
    default:
        return "Value";
    }
}

bool TakesResources(const CompiledParameter& parameter)
{
    const ParameterKind kind = parameter.signature.type.kind;
    const bool can_list_resources = kind == ParameterKind::Pointer || kind == ParameterKind::Array;
    return parameter.holds_resources && can_list_resources;
}

void AddArguments(std::ostringstream& text, const CompiledKernel& kernel)
{
    std::string names;
    text << "\nstruct " << kernel.name << "Arguments {\n";
    for (const CompiledParameter& parameter : kernel.parameters)
    {
        const std::string& name = parameter.signature.name;
        const char* const owner = TakesResources(parameter) ? "HoldingArgument" : "LaunchArgument";
        text << "    ::chrono_compute::" << owner << "<" << parameter.cpp_type << "> " << name
             << ";\n";
        names += (names.empty() ? "" : ", ") + name;
    }
    text << "\n    auto Tie() const { return std::tie(" << names << "); }\n};\n";

    text << "\ninline constexpr ::chrono_compute::LaunchParameter " << kernel.name
         << "Signature[] = {\n";
    for (const CompiledParameter& parameter : kernel.parameters)
        text << "    {\"" << parameter.signature.name << "\", ::chrono_compute::ParameterKind::"
             << NameParameterKind(parameter.signature.type.kind) << "},\n";
    text << "};\n";
}

CpuKernels DescribeCpuKernels(const CompiledModule& module, const std::string& name)
{
    CpuKernels kernels = {name, module.cuda_source, {}};
    if (module.cuda_source.empty())
        return kernels;

    for (const CompiledKernel& kernel : module.kernels)
        kernels.entry_points.push_back({kernel.name, kernel.block_shape, kernel.parameter_offsets});
    return kernels;
}

BlockLayout DescribeStructLayout(const CompiledKernel& kernel, const std::string& name)
{
    if (kernel.parameters.empty())
        return {"0", "nullptr, 0"};
    return {"sizeof(" + name + "Parameters)", name + "Offsets, std::size(" + name + "Offsets)"};
}

void AddVariantKernel(
    std::ostringstream& text,
    const CompiledKernel& kernel,
    const std::string& code,
    const CompiledVariants& variants
)
{
    const std::string backward = AddVariant(text, variants.backward);
    const std::string deterministic = AddVariant(text, variants.deterministic);
    const std::string deterministic_backward = AddVariant(text, variants.deterministic_backward);

    AddArguments(text, kernel);
    text << "\ninline constexpr ::chrono_compute::VariantKernel<" << kernel.name << "Arguments, "
         << kernel.name << "Parameters> " << kernel.name << " = {{" << code << ", " << backward
         << ", " << deterministic << ", " << deterministic_backward << "}, " << kernel.name
         << "Signature};\n";
}

void AddGenericVariantKernel(
    std::ostringstream& text,
    const CompiledKernel& kernel,
    const GenericVariants& variants,
    const IrModules& modules
)
{
    AddArguments(text, kernel);
    text << "\ninline constexpr ::chrono_compute::GenericVariantKernel<" << kernel.name
         << "Arguments, " << kernel.name << "Parameters> " << kernel.name << " = {{"
         << DescribeGenericCode(kernel.name, modules.forward, HashSignature(kernel)) << ", "
         << DescribeGenericVariant(variants.backward, modules.backward) << ", "
         << DescribeGenericVariant(variants.deterministic, modules.deterministic) << ", "
         << DescribeGenericVariant(variants.deterministic_backward, modules.deterministic_backward)
         << "}, " << kernel.name << "Signature};\n";
}

template <typename Variants>
bool HasVariants(const Variants& variants)
{
    return variants.backward || variants.deterministic;
}

template <typename Variants>
bool AnyHasVariants(const std::vector<Variants>& kernels)
{
    return std::any_of(kernels.begin(), kernels.end(), HasVariants<Variants>);
}

std::string EscapeForMake(const std::filesystem::path& path)
{
    std::string escaped;
    for (char character : path.generic_u8string())
    {
        const bool is_dollar = character == '$';
        const bool needs_backslash = character == ' ' || character == '#';
        if (is_dollar)
            escaped += '$';
        if (needs_backslash)
            escaped += '\\';
        escaped += character;
    }
    return escaped;
}

}  // namespace

std::string MakeKernelHeader(
    const SpecializableModule& specializable,
    const KernelHeaderOptions& options
)
{
    const CompiledModule& module = specializable.module;
    const bool has_generic_kernels = !specializable.generic_layouts.empty();
    std::vector<std::string> kernel_headers = {"chrono_compute/runtime/device/TypedKernel.h"};
    if (has_generic_kernels)
        kernel_headers.push_back("chrono_compute/runtime/module/Specialize.h");
    const bool has_variants =
        AnyHasVariants(specializable.variants) || AnyHasVariants(specializable.generic_variants);
    if (has_variants)
        kernel_headers.push_back("chrono_compute/runtime/module/VariantKernel.h");

    std::ostringstream text;
    AddIncludes(text, module.dependencies, options, kernel_headers);
    for (const StructLayout& layout : module.structs)
    {
        if (has_variants && layout.holds_resources)
            AddStructArguments(text, layout);
    }
    text << "\nnamespace " << options.name_space << " {\n";
    const CodeNames names = AddCode(text, module, options.stem);
    const IrModules ir_modules = AddIrModules(text, specializable, options.stem);

    for (const StructLayout& layout : module.structs)
        AddStructChecks(text, layout);
    for (size_t index = 0; index < module.kernels.size(); ++index)
    {
        const CompiledKernel& kernel = module.kernels[index];
        AddParameters(text, kernel);
        AddParameterOffsets(text, kernel);
        AddSpirv(text, kernel);
        AddMetalCode(text, kernel);
        const std::string cpu_runner = AddCpuDeclaration(text, module, kernel);
        const std::string code =
            DescribeCode(kernel, DescribeStructLayout(kernel, kernel.name), names, cpu_runner);
        const CompiledVariants& variants = specializable.variants[index];
        if (HasVariants(variants))
            AddVariantKernel(text, kernel, code, variants);
        else
            text << "\ninline constexpr ::chrono_compute::TypedKernel<" << kernel.name
                 << "Parameters> " << kernel.name << " = {" << code << "};\n";
    }
    for (const CompiledKernel& shader : module.shaders)
    {
        AddParameters(text, shader);
        AddParameterOffsets(text, shader);
        AddSpirv(text, shader);
        AddMetalCode(text, shader);
        text << "\ninline constexpr ::chrono_compute::TypedShader<" << shader.name << "Parameters> "
             << shader.name << " = {"
             << DescribeCode(
                    shader, DescribeStructLayout(shader, shader.name), names, no_cpu_runner
                )
             << "};\n";
    }
    for (size_t index = 0; index < specializable.generic_layouts.size(); ++index)
    {
        const CompiledKernel& kernel = specializable.generic_layouts[index];
        AddParameters(text, kernel);
        const GenericVariants& variants = specializable.generic_variants[index];
        if (HasVariants(variants))
            AddGenericVariantKernel(text, kernel, variants, ir_modules);
        else
            text << "\ninline constexpr ::chrono_compute::GenericKernel<" << kernel.name
                 << "Parameters> " << kernel.name << " = {"
                 << DescribeGenericCode(kernel.name, ir_modules.forward, HashSignature(kernel))
                 << "};\n";
    }
    text << "\n}  // namespace " << options.name_space << "\n";
    return text.str();
}

std::string MakeKernelSource(
    const SpecializableModule& specializable,
    const KernelHeaderOptions& options,
    const std::filesystem::path& header
)
{
    std::vector<CpuKernels> modules = {DescribeCpuKernels(specializable.module, "forward_kernels")};
    for (const CompiledVariants& variants : specializable.variants)
        for (const CompiledModule& variant : variants.List())
            modules.push_back(
                DescribeCpuKernels(variant, variant.kernels.front().name + "_kernels")
            );

    const std::string include = "#include \"" + header.filename().generic_u8string() + "\"\n";
    return MakeCpuSource({include, options.name_space}, modules);
}

std::string MakeDependencyFile(
    const std::filesystem::path& output,
    const std::vector<std::filesystem::path>& dependencies
)
{
    std::ostringstream text;
    text << EscapeForMake(output) << ":";
    for (const std::filesystem::path& dependency : dependencies)
        text << " \\\n  " << EscapeForMake(std::filesystem::weakly_canonical(dependency));
    text << "\n";
    return text.str();
}

}  // namespace chrono_compute

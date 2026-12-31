// SPDX-License-Identifier: BSD-3-Clause

#include "chrono_compute/runtime/compiler/KernelCodeWriter.h"

#include <array>
#include <cstring>
#include <iomanip>
#include <vector>

#include "chrono_compute/runtime/backends/cpu/CpuSource.h"
#include "chrono_compute/runtime/core/ContentHash.h"

namespace chrono_compute {

namespace {

constexpr const char* no_variant = "std::nullopt";

void AddWords(std::ostringstream& text, const std::vector<uint32_t>& words, const std::string& name)
{
    constexpr size_t words_per_line = 8;
    text << "inline constexpr uint32_t " << name << "[] = {";
    for (size_t index = 0; index < words.size(); ++index)
    {
        text << (index % words_per_line == 0 ? "\n    " : " ");
        text << "0x" << std::hex << std::setw(8) << std::setfill('0') << words[index] << std::dec
             << ",";
    }
    text << "\n};\n";
}

std::vector<uint32_t> PackWords(const std::string& bytes)
{
    std::vector<uint32_t> words((bytes.size() + sizeof(uint32_t) - 1) / sizeof(uint32_t));
    std::memcpy(words.data(), bytes.data(), bytes.size());
    return words;
}

std::string DescribeMetalCode(const CompiledKernel& kernel)
{
    const MetalProgram& metal = kernel.metal;
    if (metal.source.empty())
        return "{}";

    const std::string moves = kernel.name + "MetalMoves";
    const std::string listed_moves =
        metal.parameter_moves.empty() ? "nullptr, 0" : moves + ", std::size(" + moves + ")";
    return "{" + kernel.name + "_metal, " + std::to_string(metal.source.size()) + ", " +
           std::to_string(metal.parameter_slot) + ", " + listed_moves + "}";
}

std::string AddPrintfFormats(
    std::ostringstream& text,
    const CompiledPrintfFormats& formats,
    const std::string& stem
)
{
    if (formats.hashes.empty())
        return "{}";

    const std::string hashes = stem + "_printf_hashes";
    const std::string texts = stem + "_printf_texts";
    AddWords(text, formats.hashes, hashes);

    constexpr int octal_digits = 3;
    text << "inline constexpr char " << texts << "[] = \"" << std::oct << std::setfill('0');
    for (unsigned char character : formats.terminated_texts)
        text << "\\" << std::setw(octal_digits) << static_cast<int>(character);
    text << std::dec << "\";\n";
    return "{" + hashes + ", " + texts + ", std::size(" + hashes + ")}";
}

BlockLayout AddListedLayout(std::ostringstream& text, const CompiledKernel& kernel)
{
    const std::string offsets = kernel.name + "Offsets";
    text << "\ninline constexpr size_t " << offsets << "[] = {";
    for (const size_t offset : kernel.parameter_offsets)
        text << offset << ", ";
    text << "};\n";
    return {std::to_string(kernel.parameter_size), offsets + ", std::size(" + offsets + ")"};
}

std::string AddIr(
    std::ostringstream& text,
    const std::string& ir,
    const std::string& module_name,
    const std::string& stem
)
{
    const std::string words = stem + "_ir";
    const std::string module = stem + "_module";
    ContentHash hash;
    hash.Append(ir);

    text << "\n";
    AddWords(text, PackWords(ir), words);
    text << "\ninline constexpr ::chrono_compute::KernelModuleIr " << module << " = {\""
         << module_name << "\", " << words << ", " << ir.size() << ", 0x" << std::hex
         << hash.GetValue() << std::dec << "ull};\n";
    return module;
}

}  // namespace

void AddSpirv(std::ostringstream& text, const CompiledKernel& kernel)
{
    text << "\n";
    AddWords(text, kernel.spirv, kernel.name + "_spirv");
}

void AddMetalCode(std::ostringstream& text, const CompiledKernel& kernel)
{
    if (kernel.metal.source.empty())
        return;

    text << "\n";
    AddWords(text, PackWords(kernel.metal.source), kernel.name + "_metal");
    if (kernel.metal.parameter_moves.empty())
        return;

    text << "\ninline constexpr ::chrono_compute::ParameterMove " << kernel.name
         << "MetalMoves[] = {\n";
    for (const ParameterMove& move : kernel.metal.parameter_moves)
        text << "    {" << move.source << ", " << move.target << ", " << move.size << "},\n";
    text << "};\n";
}

std::string AddCpuDeclaration(
    std::ostringstream& text,
    const CompiledModule& module,
    const CompiledKernel& kernel
)
{
    if (module.cuda_source.empty())
        return no_cpu_runner;

    text << "\n" << DeclareCpuRunner(kernel.name) << ";\n";
    return "&" + NameCpuRunner(kernel.name);
}

CodeNames AddCode(std::ostringstream& text, const CompiledModule& module, const std::string& stem)
{
    const std::string cuda = stem + "_cuda";

    text << "\n";
    const std::string printf_formats = AddPrintfFormats(text, module.printf_formats, stem);
    if (module.cuda_source.empty())
        return {"nullptr, 0", printf_formats};

    AddWords(text, PackWords(module.cuda_source), cuda);
    return {cuda + ", " + std::to_string(module.cuda_source.size()), printf_formats};
}

std::string DescribeCode(
    const CompiledKernel& kernel,
    const BlockLayout& layout,
    const CodeNames& names,
    const std::string& cpu_runner
)
{
    const std::array<uint32_t, 3>& shape = kernel.block_shape;
    const std::string block_shape = "{" + std::to_string(shape[0]) + ", " +
                                    std::to_string(shape[1]) + ", " + std::to_string(shape[2]) +
                                    "}";

    std::ostringstream code;
    code << "{\"" << kernel.name << "\", " << block_shape << ", " << layout.size << ", "
         << layout.offsets << ", ";
    code << kernel.name << "_spirv, std::size(" << kernel.name << "_spirv), " << names.cuda << ", ";
    code << "0x" << std::hex << kernel.hash << std::dec << "ull, ";
    code << kernel.max_registers << "u, ::chrono_compute::any_texture_paths, "
         << DescribeMetalCode(kernel) << ", " << cpu_runner << ", " << names.printf_formats << ", "
         << (kernel.uses_reports ? "true" : "false") << "}";
    return code.str();
}

std::string AddVariant(std::ostringstream& text, const std::optional<CompiledModule>& variant)
{
    if (!variant)
        return no_variant;

    const CompiledKernel& kernel = variant->kernels.front();
    const CodeNames names = AddCode(text, *variant, kernel.name);
    AddSpirv(text, kernel);
    AddMetalCode(text, kernel);
    const std::string cpu_runner = AddCpuDeclaration(text, *variant, kernel);
    const BlockLayout layout = AddListedLayout(text, kernel);
    return "::chrono_compute::KernelCode" + DescribeCode(kernel, layout, names, cpu_runner);
}

std::string DescribeGenericCode(
    const std::string& name,
    const std::string& ir_module,
    uint64_t signature
)
{
    std::ostringstream code;
    code << "{\"" << name << "\", " << ir_module << ", 0x" << std::hex << signature << std::dec
         << "ull}";
    return code.str();
}

IrModules AddIrModules(
    std::ostringstream& text,
    const SpecializableModule& specializable,
    const std::string& stem
)
{
    const auto add = [&](const std::string& ir, const std::string& name) {
        return ir.empty() ? "" : AddIr(text, ir, stem, name);
    };
    const VariantIr& variants = specializable.variant_ir;
    return {
        add(specializable.module.ir, stem),
        add(variants.backward, stem + "_backward"),
        add(variants.deterministic, stem + "_deterministic"),
        add(variants.deterministic_backward, stem + "_deterministic_backward")
    };
}

std::string DescribeGenericVariant(
    const std::optional<GenericVariant>& variant,
    const std::string& ir_module
)
{
    if (!variant)
        return no_variant;
    return "::chrono_compute::GenericKernelCode" +
           DescribeGenericCode(variant->name, ir_module, variant->signature);
}

}  // namespace chrono_compute

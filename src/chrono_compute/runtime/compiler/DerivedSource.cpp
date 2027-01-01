// SPDX-License-Identifier: BSD-3-Clause

#include "chrono_compute/runtime/compiler/DerivedSource.h"

#include <algorithm>
#include <array>
#include <cstdint>
#include <functional>
#include <set>
#include <sstream>
#include <vector>

#include "chrono_compute/runtime/core/Format.h"

namespace chrono_compute {

namespace {

constexpr const char* deterministic_macro = "CHRONO_COMPUTE_DETERMINISTIC";
constexpr const char* hide_entry_points =
    "#define shader(stage) ForceInline\n#define numthreads(x, y, z) ForceInline\n";
constexpr const char* show_entry_points = "#undef shader\n#undef numthreads\n";

std::string ListParameters(
    const std::vector<EntryParameter>& parameters,
    const std::function<std::string(const EntryParameter&)>& describe
)
{
    std::string listed;
    for (const EntryParameter& parameter : parameters)
        listed += (listed.empty() ? "" : ", ") + describe(parameter);
    return listed;
}

std::string DeclareBodyParameter(const EntryParameter& parameter)
{
    return FormatText("no_diff {} {}", parameter.slang_type, parameter.name);
}

std::string DeclareEntryParameter(const EntryParameter& parameter)
{
    const bool is_system_value = !parameter.semantic.empty();
    return is_system_value
               ? FormatText("{} {}: {}", parameter.slang_type, parameter.name, parameter.semantic)
               : FormatText("uniform {} {}", parameter.slang_type, parameter.name);
}

std::string ListNames(const std::vector<EntryParameter>& parameters)
{
    return ListParameters(parameters, [](const EntryParameter& parameter) {
        return parameter.name;
    });
}

std::string DeclareEntryPoint(const CompiledKernel& kernel)
{
    std::ostringstream text;
    text << "[shader(\"compute\")]\n";
    if (kernel.max_registers != unlimited_registers)
        text << "[CudaMaxRegisters(" << kernel.max_registers << ")]\n";

    const std::array<uint32_t, 3>& block = kernel.block_shape;
    text << "[numthreads(" << block[0] << ", " << block[1] << ", " << block[2] << ")]\n";
    return text.str();
}

std::string PlaceText(const SlangSource& source)
{
    return "#line 1 \"" + source.path.generic_u8string() + "\"\n" + source.text + "\n\n";
}

bool AddsFloatsAtomically(const std::vector<uint32_t>& spirv)
{
    constexpr size_t header_words = 5;
    constexpr uint32_t type_int = 21;
    constexpr uint32_t atomic_compare_exchange = 230;
    constexpr uint32_t atomic_float_add = 6035;
    constexpr uint32_t double_bits = 64;

    std::set<uint32_t> double_words;
    size_t word_count = 0;
    for (size_t word = header_words; word < spirv.size(); word += word_count)
    {
        const uint32_t operation = spirv[word] & 0xffff;
        word_count = std::max(spirv[word] >> 16, 1u);
        if (operation == type_int && spirv[word + 2] == double_bits)
            double_words.insert(spirv[word + 1]);

        const bool combines_doubles =
            operation == atomic_compare_exchange && double_words.count(spirv[word + 1]) != 0;
        if (operation == atomic_float_add || combines_doubles)
            return true;
    }
    return false;
}

bool TakesAppendArray(const CompiledKernel& kernel)
{
    return std::any_of(
        kernel.parameters.begin(), kernel.parameters.end(), [](const CompiledParameter& parameter) {
            return parameter.signature.type.kind == ParameterKind::AppendArray;
        }
    );
}

bool IsThreadIndex(const EntryParameter& parameter)
{
    return parameter.semantic == "SV_DISPATCHTHREADID";
}

std::string ConvertThreadIndex(const std::string& thread, const std::string& slang_type)
{
    const bool is_plane = slang_type.find(",2>") != std::string::npos;
    const bool is_space = slang_type.find(",3>") != std::string::npos;
    const char* components = is_space ? ".xyz" : is_plane ? ".xy" : ".x";
    return slang_type + "(" + thread + components + ")";
}

std::string WriteBackwardEntry(const CompiledKernel& kernel)
{
    const std::vector<EntryParameter>& parameters = kernel.entry_parameters;
    const std::string names = ListNames(parameters);

    const TypeParameters& types = kernel.type_parameters;
    const std::string body = kernel.name + "BackwardBody";
    const std::string specialized_body = types.declaration.empty() ? body : body + types.arguments;

    std::ostringstream text;
    text << "[Differentiable]\n";
    text << "void " << body << types.declaration << "("
         << ListParameters(parameters, DeclareBodyParameter) << ")\n";
    text << "{\n    " << kernel.name << types.arguments << "(" << names << ");\n}\n\n";

    text << DeclareEntryPoint(kernel);
    text << "void " << kernel.name << backward_suffix << types.declaration << "("
         << ListParameters(parameters, DeclareEntryParameter) << ")\n";
    text << "{\n    bwd_diff(" << specialized_body << ")(" << names << ");\n}\n\n";
    return text.str();
}

std::string WriteDeterministicEntry(const CompiledKernel& kernel)
{
    const std::vector<EntryParameter>& parameters = kernel.entry_parameters;
    const TypeParameters& types = kernel.type_parameters;
    const std::string log = "deterministic_scatter_log";
    const std::string strides = "deterministic_thread_strides";
    const std::string thread = "deterministic_thread";

    std::vector<EntryParameter> declared = parameters;
    declared.erase(std::remove_if(declared.begin(), declared.end(), IsThreadIndex), declared.end());
    const std::string arguments = ListParameters(parameters, [&](const EntryParameter& parameter) {
        return IsThreadIndex(parameter) ? ConvertThreadIndex(thread, parameter.slang_type)
                                        : parameter.name;
    });

    std::ostringstream text;
    text << DeclareEntryPoint(kernel);
    text << "void " << kernel.name << deterministic_suffix << types.declaration << "("
         << ListParameters(declared, DeclareEntryParameter) << (declared.empty() ? "" : ", ")
         << "uniform uint64_t " << log << ", uniform uint2 " << strides << ", uint3 " << thread
         << ": SV_DispatchThreadID)\n";
    text << "{\n    chrono_compute::scatter_log = Ptr<chrono_compute::ScatterLog>(" << log
         << ");\n";
    text << "    chrono_compute::launch_thread = " << thread << ".x + dot(" << thread << ".yz, "
         << strides << ");\n";
    text << "    " << kernel.name << types.arguments << "(" << arguments << ");\n}\n\n";
    return text.str();
}

}  // namespace

SlangSource MakeBackwardSource(
    const SlangSource& forward,
    const std::vector<CompiledKernel>& kernels
)
{
    const std::string unless_wrapped_again = std::string("#ifndef ") + deterministic_macro + "\n";

    std::ostringstream text;
    text << unless_wrapped_again << hide_entry_points << "#endif\n" << PlaceText(forward);
    text << unless_wrapped_again << show_entry_points << "#endif\n";
    for (const CompiledKernel& kernel : kernels)
        text << WriteBackwardEntry(kernel);

    SlangSource backward = forward;
    backward.text = text.str();
    backward.macros.push_back("CHRONO_COMPUTE_BACKWARD");
    return backward;
}

SlangSource MakeDeterministicSource(
    const SlangSource& original,
    const std::vector<CompiledKernel>& kernels
)
{
    std::ostringstream text;
    text << hide_entry_points << PlaceText(original) << show_entry_points;
    text << "#include \"chrono_compute/runtime/array/AppendArrayView.h\"\n"
            "#include \"chrono_compute/runtime/atomics/ScatterLog.h\"\n";
    for (const CompiledKernel& kernel : kernels)
        text << WriteDeterministicEntry(kernel);

    SlangSource deterministic = original;
    deterministic.text = text.str();
    deterministic.macros.push_back(deterministic_macro);
    return deterministic;
}

bool DependsOnThreadOrder(const CompiledKernel& kernel)
{
    return AddsFloatsAtomically(kernel.spirv) || TakesAppendArray(kernel);
}

}  // namespace chrono_compute

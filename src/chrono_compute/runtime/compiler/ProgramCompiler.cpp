// SPDX-License-Identifier: BSD-3-Clause

#include "chrono_compute/runtime/compiler/ProgramCompiler.h"

#include <algorithm>
#include <cstring>
#include <utility>

#include "chrono_compute/runtime/compiler/KernelReflection.h"
#include "chrono_compute/runtime/core/ContentHash.h"
#include "chrono_compute/runtime/core/Error.h"

namespace chrono_compute {

namespace {

void HashKernels(CompiledModule& module)
{
    ContentHash code;
    code.Append(module.cuda_source);
    for (std::vector<CompiledKernel>* group : {&module.kernels, &module.shaders})
    {
        for (CompiledKernel& kernel : *group)
        {
            ContentHash hash = code;
            hash.Append(kernel.name);
            hash.Append(kernel.spirv.data(), kernel.spirv.size() * sizeof(uint32_t));
            hash.Append(kernel.metal.source);
            kernel.hash = hash.GetValue();
        }
    }
}

CompiledPrintfFormats ListPrintfFormats(const slang::ProgramLayout& layout)
{
    CompiledPrintfFormats formats;
    for (SlangUInt index = 0; index < layout.getHashedStringCount(); ++index)
    {
        size_t size = 0;
        const char* text = layout.getHashedString(index, &size);
        formats.hashes.push_back(spComputeStringHash(text, size));
        formats.terminated_texts.append(text, size).push_back('\0');
    }
    return formats;
}

CompiledKernel& FindEntry(CompiledModule& module, slang::EntryPointReflection& entry)
{
    std::vector<CompiledKernel>& group =
        RunsOnGraphicsQueue(entry) ? module.shaders : module.kernels;
    const auto has_name = [&](const CompiledKernel& kernel) {
        return kernel.name == entry.getName();
    };
    return *std::find_if(group.begin(), group.end(), has_name);
}

void AddSpirv(const SlangSession& session, slang::IComponentType& composed, CompiledModule& module)
{
    const Slang::ComPtr<slang::IComponentType> program = session.Link(composed);
    slang::ProgramLayout& layout = session.FindLayout(*program);
    module.printf_formats = ListPrintfFormats(layout);

    ModuleReflection reflection = ReflectModule(layout);
    module.kernels = std::move(reflection.kernels);
    module.shaders = std::move(reflection.shaders);
    module.structs = std::move(reflection.structs);

    for (size_t index = 0; index < layout.getEntryPointCount(); ++index)
    {
        CompiledKernel& kernel = FindEntry(module, *layout.getEntryPointByIndex(index));
        const Slang::ComPtr<ISlangBlob> code = session.GenerateKernelCode(*program, index);
        kernel.spirv.resize(code->getBufferSize() / sizeof(uint32_t));
        std::memcpy(kernel.spirv.data(), code->getBufferPointer(), code->getBufferSize());
        kernel.uses_reports = session.UsesReports(*program, index);
    }
}

std::vector<CompiledModule> CompileSpirv(const ProgramSource& source)
{
    const SlangSession session = source.OpenSession(SlangTarget::Spirv);
    std::vector<CompiledModule> modules;
    for (const ComposedPrograms& programs : source.compose(session))
    {
        CompiledModule& module = modules.emplace_back();
        module.dependencies = session.ListDependencies();
        if (!programs.empty())
            AddSpirv(session, *programs.front(), module);
    }
    return modules;
}

void AddCudaSource(
    const SlangSession& session,
    slang::IComponentType& composed,
    CompiledModule& module
)
{
    try
    {
        module.cuda_source = ReadBlob(session.GenerateCode(*session.Link(composed)));
    }
    catch (const ArgumentError& error)
    {
        module.cuda_diagnostics = error.what();
    }
}

void AddCudaSources(const ProgramSource& source, std::vector<CompiledModule>& modules)
{
    try
    {
        const SlangSession session = source.OpenSession(SlangTarget::Cuda);
        const std::vector<ComposedPrograms> composed = source.compose(session);
        for (size_t index = 0; index < modules.size(); ++index)
        {
            if (!modules[index].kernels.empty())
                AddCudaSource(session, *composed[index].front(), modules[index]);
        }
    }
    catch (const ArgumentError& error)
    {
        for (CompiledModule& module : modules)
            module.cuda_diagnostics = error.what();
    }
}

std::vector<ParameterMove> PairRanges(
    const std::vector<ParameterRange>& sources,
    const std::vector<ParameterRange>& targets
)
{
    std::vector<ParameterMove> moves;
    for (size_t index = 0; index < sources.size(); ++index)
    {
        const ParameterRange& source = sources[index];
        const ParameterRange& target = targets.at(index);
        const size_t size = std::min(source.size, target.size);

        const bool extends_last = !moves.empty() && source.offset - moves.back().source ==
                                                        target.offset - moves.back().target;
        if (extends_last)
            moves.back().size = source.offset + size - moves.back().source;
        else
            moves.push_back({source.offset, target.offset, size});
    }
    return moves;
}

MetalProgram MakeMetalProgram(
    const SlangSession& session,
    slang::IComponentType& composed,
    const CompiledKernel& kernel
)
{
    MetalProgram metal;
    try
    {
        const Slang::ComPtr<slang::IComponentType> program = session.Link(composed);
        const MetalReflection reflection = ReflectMetalKernel(session.FindLayout(*program));
        metal.source = ReadBlob(session.GenerateCode(*program));
        metal.parameter_slot = reflection.parameter_slot;
        metal.parameter_moves = PairRanges(kernel.parameter_ranges, reflection.parameter_ranges);
    }
    catch (const ArgumentError& error)
    {
        metal.diagnostics = error.what();
    }
    return metal;
}

void AddMetalSources(const ProgramSource& source, std::vector<CompiledModule>& modules)
{
    try
    {
        const SlangSession session = source.OpenSession(SlangTarget::Metal);
        const std::vector<ComposedPrograms> composed = source.compose(session);
        for (size_t index = 0; index < modules.size(); ++index)
        {
            for (const Slang::ComPtr<slang::IComponentType>& program : composed[index])
            {
                CompiledKernel& kernel = FindEntry(
                    modules[index], *session.FindLayout(*program).getEntryPointByIndex(0)
                );
                kernel.metal = MakeMetalProgram(session, *program, kernel);
            }
        }
    }
    catch (const ArgumentError& error)
    {
        for (CompiledModule& module : modules)
            for (std::vector<CompiledKernel>* group : {&module.kernels, &module.shaders})
                for (CompiledKernel& kernel : *group)
                    kernel.metal.diagnostics = error.what();
    }
}

}  // namespace

std::vector<CompiledModule> CompilePrograms(const ProgramSource& source)
{
    std::vector<CompiledModule> modules = CompileSpirv(source);
    const bool has_kernels =
        std::any_of(modules.begin(), modules.end(), [](const CompiledModule& module) {
            return !module.kernels.empty();
        });
    if (has_kernels)
        AddCudaSources(source, modules);
    if (source.metal_output == MetalOutput::Source)
        AddMetalSources(source, modules);
    for (CompiledModule& module : modules)
        HashKernels(module);
    return modules;
}

}  // namespace chrono_compute

// SPDX-License-Identifier: BSD-3-Clause

#include "chrono_compute/runtime/compiler/SlangSession.h"

#include <algorithm>
#include <cstring>
#include <optional>
#include <utility>

#include "miniz.h"
#include <slang-com-helper.h>

#include "chrono_compute/runtime/compiler/KernelReflection.h"
#include "chrono_compute/runtime/core/Error.h"
#include "chrono_compute/runtime/types/IndexFault.h"
#include "chrono_compute/runtime/types/Prelude.h"

namespace chrono_compute {

namespace {

slang::CompilerOptionEntry MakeIntOption(slang::CompilerOptionName name, int value)
{
    slang::CompilerOptionEntry entry = {};
    entry.name = name;
    entry.value.kind = slang::CompilerOptionValueKind::Int;
    entry.value.intValue0 = value;
    return entry;
}

slang::CompilerOptionEntry MakeTextOption(slang::CompilerOptionName name, const char* value)
{
    slang::CompilerOptionEntry entry = {};
    entry.name = name;
    entry.value.kind = slang::CompilerOptionValueKind::String;
    entry.value.stringValue0 = value;
    return entry;
}

struct TargetSettings {
    SlangCompileTarget format;
    SlangProfileID profile;
    std::vector<slang::CompilerOptionEntry> target_options;
    std::vector<slang::CompilerOptionEntry> session_options;
};

TargetSettings DescribeTarget(slang::IGlobalSession& global, SlangTarget target)
{
    TargetSettings settings = {};
    settings.target_options = {MakeIntOption(slang::CompilerOptionName::MatrixLayoutRow, 1)};
    settings.session_options = {
        MakeTextOption(slang::CompilerOptionName::WarningsAsErrors, "all"),
        MakeIntOption(slang::CompilerOptionName::BindlessSpaceIndex, descriptor_table_space),
    };

    switch (target)
    {
    case SlangTarget::Spirv: {
        const SlangCapabilityID ray_queries = global.findCapability("spvRayQueryKHR");
        settings.format = SLANG_SPIRV;
        settings.profile = global.findProfile("spirv_1_6");
        settings.target_options.insert(
            settings.target_options.end(),
            {
                MakeIntOption(slang::CompilerOptionName::GLSLForceScalarLayout, 1),
                MakeIntOption(slang::CompilerOptionName::VulkanUseEntryPointName, 1),
                MakeIntOption(slang::CompilerOptionName::Capability, ray_queries),
            }
        );
        return settings;
    }
    case SlangTarget::Cuda:
    case SlangTarget::Metal: {
        constexpr const char* unsupported_precise_warning = "56005";
        settings.format = target == SlangTarget::Cuda ? SLANG_CUDA_SOURCE : SLANG_METAL;
        settings.target_options.push_back(MakeIntOption(
            slang::CompilerOptionName::LineDirectiveMode, SLANG_LINE_DIRECTIVE_MODE_NONE
        ));
        settings.session_options.push_back(
            MakeTextOption(slang::CompilerOptionName::DisableWarning, unsupported_precise_warning)
        );
        if (target == SlangTarget::Metal)
            settings.session_options.push_back(
                MakeIntOption(slang::CompilerOptionName::IgnoreCapabilities, 1)
            );
        return settings;
    }
    }
    throw ArgumentError("Unknown Slang target {}", static_cast<int>(target));
}

std::string CompressIr(ISlangBlob& ir)
{
    const uint64_t size = ir.getBufferSize();
    mz_ulong compressed_size = mz_compressBound(static_cast<mz_ulong>(size));
    std::string compressed(sizeof(size) + compressed_size, '\0');
    std::memcpy(compressed.data(), &size, sizeof(size));

    const int status = mz_compress2(
        reinterpret_cast<unsigned char*>(compressed.data() + sizeof(size)),
        &compressed_size,
        static_cast<const unsigned char*>(ir.getBufferPointer()),
        static_cast<mz_ulong>(size),
        MZ_BEST_SPEED
    );
    if (status != MZ_OK)
        throw Error("Compressing {} bytes of Slang IR failed with status {}", size, status);

    compressed.resize(sizeof(size) + compressed_size);
    return compressed;
}

std::string ExpandIr(std::string_view compressed)
{
    uint64_t size = 0;
    if (compressed.size() < sizeof(size))
        throw ArgumentError("{} bytes are too few to hold Slang IR", compressed.size());
    std::memcpy(&size, compressed.data(), sizeof(size));
    compressed.remove_prefix(sizeof(size));

    std::string ir(size, '\0');
    mz_ulong expanded_size = static_cast<mz_ulong>(size);
    const int status = mz_uncompress(
        reinterpret_cast<unsigned char*>(ir.data()),
        &expanded_size,
        reinterpret_cast<const unsigned char*>(compressed.data()),
        static_cast<mz_ulong>(compressed.size())
    );
    if (status != MZ_OK || expanded_size != size)
        throw ArgumentError("The compressed Slang IR doesn't expand to {} bytes", size);
    return ir;
}

}  // namespace

std::string ReadBlob(ISlangBlob* blob)
{
    if (!blob)
        return "";
    return std::string(static_cast<const char*>(blob->getBufferPointer()), blob->getBufferSize());
}

SlangSession::SlangSession(
    slang::IGlobalSession& global,
    SlangTarget target,
    std::string label,
    const std::vector<std::filesystem::path>& include_directories,
    const std::vector<std::string>& macros,
    const std::vector<SourceFile>& files
)
    : m_target(target),
      m_label(std::move(label)),
      m_file_system(files)
{
    const TargetSettings settings = DescribeTarget(global, target);
    slang::TargetDesc target_desc = {};
    target_desc.format = settings.format;
    target_desc.profile = settings.profile;
    target_desc.compilerOptionEntries = settings.target_options.data();
    target_desc.compilerOptionEntryCount = static_cast<uint32_t>(settings.target_options.size());

    std::vector<std::string> directories;
    for (const std::filesystem::path& directory : include_directories)
        directories.push_back(directory.u8string());
    std::vector<const char*> search_paths;
    for (const std::string& directory : directories)
        search_paths.push_back(directory.c_str());

    std::vector<slang::PreprocessorMacroDesc> macro_descriptions;
    for (const std::string& macro : macros)
        macro_descriptions.push_back({macro.c_str(), "1"});

    slang::SessionDesc session = {};
    session.targets = &target_desc;
    session.targetCount = 1;
    session.searchPaths = search_paths.data();
    session.searchPathCount = static_cast<SlangInt>(search_paths.size());
    session.preprocessorMacros = macro_descriptions.data();
    session.preprocessorMacroCount = static_cast<SlangInt>(macro_descriptions.size());
    session.compilerOptionEntries = settings.session_options.data();
    session.compilerOptionEntryCount = static_cast<uint32_t>(settings.session_options.size());
    session.fileSystem = &m_file_system;
    const SlangResult created = global.createSession(session, m_session.writeRef());
    Require(SLANG_SUCCEEDED(created), nullptr);
}

SlangTarget SlangSession::GetTarget() const
{
    return m_target;
}

slang::IModule& SlangSession::LoadSource(
    const std::string& name,
    const std::filesystem::path& path,
    const std::string& text
) const
{
    Slang::ComPtr<ISlangBlob> diagnostics;
    slang::IModule* module = m_session->loadModuleFromSourceString(
        name.c_str(), path.u8string().c_str(), text.c_str(), diagnostics.writeRef()
    );
    Require(module != nullptr, diagnostics);
    return *module;
}

slang::IModule& SlangSession::LoadIr(const SlangModuleIr& ir) const
{
    const std::string expanded = ExpandIr(ir.compressed);
    const Slang::ComPtr<ISlangBlob> bytes(slang_createBlob(expanded.data(), expanded.size()));
    Slang::ComPtr<ISlangBlob> diagnostics;
    slang::IModule* module = m_session->loadModuleFromIRBlob(
        ir.name.c_str(), (ir.name + ".slang-module").c_str(), bytes, diagnostics.writeRef()
    );
    Require(module != nullptr, diagnostics);
    return *module;
}

Slang::ComPtr<slang::IEntryPoint> SlangSession::FindKernel(
    slang::IModule& module,
    const std::string& name
) const
{
    Slang::ComPtr<slang::IEntryPoint> kernel;
    if (SLANG_FAILED(module.findEntryPointByName(name.c_str(), kernel.writeRef())))
        throw ArgumentError("{} has no kernel named {}", module.getName(), name);
    return kernel;
}

std::vector<Slang::ComPtr<slang::IEntryPoint>> SlangSession::ListKernels(
    slang::IModule& module
) const
{
    std::vector<Slang::ComPtr<slang::IEntryPoint>> kernels(module.getDefinedEntryPointCount());
    if (kernels.empty())
        throw ArgumentError("{} defines no kernels", m_label);

    for (size_t index = 0; index < kernels.size(); ++index)
        module.getDefinedEntryPoint(static_cast<SlangInt32>(index), kernels[index].writeRef());
    return kernels;
}

std::vector<Slang::ComPtr<slang::IEntryPoint>> SlangSession::ListGenericKernels(
    slang::IModule& module
) const
{
    std::vector<Slang::ComPtr<slang::IEntryPoint>> generic;
    for (const Slang::ComPtr<slang::IEntryPoint>& kernel : ListKernels(module))
        if (IsGeneric(*kernel))
            generic.push_back(kernel);
    return generic;
}

std::vector<Slang::ComPtr<slang::IEntryPoint>> SlangSession::ListPlainKernels(
    slang::IModule& module
) const
{
    std::vector<Slang::ComPtr<slang::IEntryPoint>> plain;
    for (const Slang::ComPtr<slang::IEntryPoint>& kernel : ListKernels(module))
        if (!IsGeneric(*kernel) && CanTargetRun(*kernel))
            plain.push_back(kernel);
    return plain;
}

Slang::ComPtr<slang::IComponentType> SlangSession::Compose(
    const std::vector<slang::IComponentType*>& parts
) const
{
    Slang::ComPtr<slang::IComponentType> composite;
    Slang::ComPtr<ISlangBlob> diagnostics;
    const SlangResult composed = m_session->createCompositeComponentType(
        parts.data(),
        static_cast<SlangInt>(parts.size()),
        composite.writeRef(),
        diagnostics.writeRef()
    );
    Require(SLANG_SUCCEEDED(composed), diagnostics);
    return composite;
}

Slang::ComPtr<slang::IComponentType> SlangSession::Specialize(
    slang::IModule& module,
    slang::IEntryPoint& kernel,
    const std::vector<std::string>& type_arguments
) const
{
    const Slang::ComPtr<slang::IComponentType> generic = Compose({&module, &kernel});
    const SlangInt parameter_count = generic->getSpecializationParamCount();
    if (parameter_count != static_cast<SlangInt>(type_arguments.size()))
        throw ArgumentError(
            "{} takes {} type arguments, not {}", m_label, parameter_count, type_arguments.size()
        );

    std::vector<slang::SpecializationArg> arguments;
    for (const std::string& type_name : type_arguments)
        arguments.push_back(slang::SpecializationArg::fromType(&FindType(module, type_name)));

    Slang::ComPtr<slang::IComponentType> specialized;
    Slang::ComPtr<ISlangBlob> diagnostics;
    const SlangResult result = generic->specialize(
        arguments.data(),
        static_cast<SlangInt>(arguments.size()),
        specialized.writeRef(),
        diagnostics.writeRef()
    );
    Require(SLANG_SUCCEEDED(result), diagnostics);
    return specialized;
}

Slang::ComPtr<slang::IComponentType> SlangSession::Link(slang::IComponentType& component) const
{
    Slang::ComPtr<slang::IComponentType> program;
    Slang::ComPtr<ISlangBlob> diagnostics;
    const SlangResult linked = component.link(program.writeRef(), diagnostics.writeRef());
    Require(SLANG_SUCCEEDED(linked), diagnostics);
    return program;
}

Slang::ComPtr<ISlangBlob> SlangSession::GenerateCode(slang::IComponentType& program) const
{
    Slang::ComPtr<ISlangBlob> code;
    Slang::ComPtr<ISlangBlob> diagnostics;
    const SlangResult generated = program.getTargetCode(0, code.writeRef(), diagnostics.writeRef());
    Require(SLANG_SUCCEEDED(generated), diagnostics);
    return code;
}

Slang::ComPtr<ISlangBlob> SlangSession::GenerateKernelCode(
    slang::IComponentType& program,
    size_t index
) const
{
    Slang::ComPtr<ISlangBlob> code;
    Slang::ComPtr<ISlangBlob> diagnostics;
    const SlangResult generated = program.getEntryPointCode(
        static_cast<SlangInt>(index), 0, code.writeRef(), diagnostics.writeRef()
    );
    Require(SLANG_SUCCEEDED(generated), diagnostics);
    return code;
}

const std::vector<std::filesystem::path>& SlangSession::ListDependencies() const
{
    return m_file_system.GetDiskFiles();
}

slang::TypeReflection& SlangSession::FindType(slang::IModule& module, const std::string& name) const
{
    slang::TypeReflection* type = module.getLayout()->findTypeByName(name.c_str());
    if (!type)
        throw ArgumentError("{} has no type named {}", module.getName(), name);
    return *type;
}

slang::FunctionReflection& SlangSession::FindOverload(
    slang::IModule& module,
    const SlangCall& call
) const
{
    slang::ProgramLayout& layout = *module.getLayout();
    slang::FunctionReflection* function = layout.findFunctionByName(call.function.c_str());
    if (!function)
        function = layout.findFunctionByName(("chrono_compute." + call.function).c_str());
    if (!function)
        throw ArgumentError("{} has no function named {}", m_label, call.function);

    std::vector<slang::TypeReflection*> types;
    std::string listed;
    for (const std::string& name : call.argument_types)
    {
        types.push_back(&FindType(module, name));
        listed += (listed.empty() ? "" : ", ") + name;
    }

    slang::FunctionReflection* overload =
        function->specializeWithArgTypes(static_cast<uint32_t>(types.size()), types.data());
    if (!overload || overload->isOverloaded())
        throw ArgumentError("{} cannot be called with ({})", call.function, listed);
    return *overload;
}

bool SlangSession::UsesReports(slang::IComponentType& program, size_t index) const
{
    Slang::ComPtr<slang::IMetadata> metadata;
    Slang::ComPtr<ISlangBlob> diagnostics;
    const SlangResult found = program.getEntryPointMetadata(
        static_cast<SlangInt>(index), 0, metadata.writeRef(), diagnostics.writeRef()
    );
    Require(SLANG_SUCCEEDED(found), diagnostics);

    bool is_used = false;
    metadata->isParameterLocationUsed(
        SLANG_PARAMETER_CATEGORY_DESCRIPTOR_TABLE_SLOT,
        device_binding_space,
        index_fault_binding,
        is_used
    );
    return is_used;
}

slang::ProgramLayout& SlangSession::FindLayout(slang::IComponentType& component) const
{
    Slang::ComPtr<ISlangBlob> diagnostics;
    slang::ProgramLayout* layout = component.getLayout(0, diagnostics.writeRef());
    Require(layout != nullptr, diagnostics);
    return *layout;
}

std::string SlangSession::Serialize(slang::IModule& module) const
{
    Slang::ComPtr<ISlangBlob> ir;
    if (SLANG_FAILED(module.serialize(ir.writeRef())))
        throw Error("Slang could not serialize {}", m_label);
    return CompressIr(*ir);
}

bool SlangSession::IsGeneric(slang::IEntryPoint& kernel)
{
    return kernel.getSpecializationParamCount() > 0;
}

bool SlangSession::CanTargetRun(slang::IEntryPoint& kernel) const
{
    const bool draws = m_target != SlangTarget::Cuda;
    return draws || !RunsOnGraphicsQueue(*FindLayout(kernel).getEntryPointByIndex(0));
}

void SlangSession::Require(bool succeeded, ISlangBlob* diagnostics) const
{
    if (!succeeded)
        throw ArgumentError("Slang could not compile {}\n{}", m_label, ReadBlob(diagnostics));
}

}  // namespace chrono_compute

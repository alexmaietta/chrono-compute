// SPDX-License-Identifier: BSD-3-Clause

#include "chrono_compute/runtime/module/Module.h"

#include <algorithm>
#include <atomic>
#include <map>
#include <memory>
#include <mutex>
#include <optional>
#include <utility>

#include "chrono_compute/runtime/compiler/CompiledModule.h"
#include "chrono_compute/runtime/compiler/DerivedSource.h"
#include "chrono_compute/runtime/compiler/SlangCompiler.h"
#include "chrono_compute/runtime/core/ContentHash.h"
#include "chrono_compute/runtime/core/Error.h"
#include "chrono_compute/runtime/core/Logger.h"
#include "chrono_compute/runtime/module/ModuleCache.h"
#include "chrono_compute/runtime/module/SlangTypes.h"
#include "chrono_compute/runtime/types/TextureView.h"

namespace chrono_compute {

namespace {

std::atomic<KernelMode>& AccessKernelMode()
{
    static std::atomic<KernelMode> mode = KernelMode::Release;
    return mode;
}

std::vector<std::string> ListModeMacros()
{
    if (GetKernelMode() == KernelMode::Debug)
        return {"CHRONO_COMPUTE_DEBUG"};
    return {};
}

uint64_t MakeSpecializationKey(
    uint64_t module_key,
    const std::string& kernel,
    const std::vector<std::string>& type_arguments
)
{
    ContentHash hash = StartCacheKey();
    hash.Append(&module_key, sizeof(module_key));
    hash.Append(kernel);
    for (const std::string& type_argument : type_arguments)
        hash.Append(type_argument);
    return hash.GetValue();
}

std::string NameTypeArgument(ParameterKind kind, const ParameterType& argument)
{
    const bool reads_texels = kind == ParameterKind::Texture1D ||
                              kind == ParameterKind::Texture2D || kind == ParameterKind::Texture3D;
    if (!reads_texels)
        return NameSlangType(argument.dtype);

    for (const TexelEncodingName& named : texel_encoding_names)
    {
        const bool has_texel_type = named.encoding != TexelEncoding::Compressed;
        if (named.encoding == argument.encoding && has_texel_type)
            return named.name;
    }
    return "AnyTexels";
}

struct InferredType {
    std::string type;
    std::string parameter;
};

using DescribedStructs = std::map<std::string, DataType>;

std::optional<DataType> DescribeField(const CompiledField& field, const DescribedStructs& described)
{
    if (field.dtype)
        return field.dtype;

    const auto nested = described.find(field.struct_name);
    if (nested == described.end())
        return std::nullopt;
    return nested->second;
}

std::optional<DataType> DescribeReflectedStruct(
    const StructLayout& layout,
    const DescribedStructs& described
)
{
    std::vector<StructMember> members;
    for (const CompiledField& field : layout.fields)
    {
        const std::optional<DataType> dtype = DescribeField(field, described);
        if (!dtype)
            return std::nullopt;
        members.push_back({field.name, *dtype});
    }
    if (members.empty())
        return std::nullopt;

    const DataType dtype = DefineStruct(layout.name, members);
    const bool matches_size = static_cast<size_t>(dtype.GetSize()) == layout.stride;
    const bool matches_offsets = std::equal(
        dtype.fields.begin(),
        dtype.fields.end(),
        layout.fields.begin(),
        [](const StructField& defined, const CompiledField& reflected) {
            return static_cast<size_t>(defined.offset) == reflected.offset;
        }
    );
    if (!matches_size || !matches_offsets)
        return std::nullopt;
    return dtype;
}

DescribedStructs DescribeReflectedStructs(const std::vector<StructLayout>& layouts)
{
    DescribedStructs described;
    for (const DataType& view : texture_view_dtypes)
        described.emplace(view.struct_name, view);
    for (const StructLayout& layout : layouts)
    {
        if (const std::optional<DataType> dtype = DescribeReflectedStruct(layout, described))
            described.emplace(layout.name, *dtype);
    }
    return described;
}

KernelParameter DescribeParameter(
    const CompiledParameter& parameter,
    const DescribedStructs& described
)
{
    KernelParameter signature = parameter.signature;
    const auto element = described.find(parameter.element_struct);
    if (element != described.end())
        signature.type.dtype = element->second;
    return signature;
}

}  // namespace

struct ModuleSource {
    SlangSource slang;
    std::string type_arguments;
};

struct ModuleState {
    ModuleState(
        std::string module_name,
        uint64_t module_key,
        ModuleSource module_source,
        CompiledModule compiled_module
    )
        : name(std::move(module_name)),
          key(module_key),
          source(std::move(module_source)),
          compiled(std::move(compiled_module))
    {
        const DescribedStructs described = DescribeReflectedStructs(compiled.structs);
        for (const CompiledKernel& kernel : compiled.kernels)
        {
            codes.push_back(DescribeKernelCode(compiled, kernel));

            std::vector<KernelParameter> signature;
            for (const CompiledParameter& parameter : kernel.parameters)
                signature.push_back(DescribeParameter(parameter, described));
            parameters.push_back(std::move(signature));
        }
    }

    ModuleState(const ModuleState&) = delete;
    ModuleState& operator=(const ModuleState&) = delete;

    std::string name;
    uint64_t key;
    ModuleSource source;
    CompiledModule compiled;
    std::vector<KernelCode> codes;
    std::vector<std::vector<KernelParameter>> parameters;
    mutable std::mutex derived_mutex;
    mutable std::map<std::vector<std::string>, std::shared_ptr<const ModuleState>> specializations;
    mutable std::map<size_t, std::shared_ptr<const ModuleState>> backward_kernels;
    mutable std::map<size_t, std::shared_ptr<const ModuleState>> deterministic_kernels;
};

namespace {

std::shared_ptr<const ModuleState> CompileModuleState(
    const std::string& name,
    const SlangSource& source
)
{
    const uint64_t key = MakeCacheKey(source);
    CompiledModule compiled =
        CompileOrLoadModule({name, key}, source.text, [&](const SlangCompiler& compiler) {
            return compiler.Compile(source);
        });
    return std::make_shared<const ModuleState>(
        name, key, ModuleSource{source, ""}, std::move(compiled)
    );
}

std::string WriteTypeArguments(const std::vector<std::string>& type_arguments)
{
    std::string listed;
    for (const std::string& type_argument : type_arguments)
        listed += (listed.empty() ? "" : ", ") + type_argument;
    return "<" + listed + ">";
}

std::shared_ptr<const ModuleState> CompileDerivedKernel(
    const std::string& module_name,
    const SlangSource& derived,
    const std::string& kernel
)
{
    const uint64_t key = MakeCacheKey(derived);
    const std::string name = module_name + "." + kernel;
    CompiledModule compiled =
        CompileOrLoadModule({name, key}, derived.text, [&](const SlangCompiler& compiler) {
            return compiler.CompileKernel(derived, kernel);
        });
    return std::make_shared<const ModuleState>(
        name, key, ModuleSource{derived, ""}, std::move(compiled)
    );
}

CompiledKernel FixTypeArguments(const ModuleState& module, size_t index)
{
    CompiledKernel kernel = module.compiled.kernels[index];
    kernel.type_parameters = {"", module.source.type_arguments};
    return kernel;
}

}  // namespace

KernelMode GetKernelMode()
{
    return AccessKernelMode();
}

void SetKernelMode(KernelMode mode)
{
    AccessKernelMode() = mode;
}

Kernel::Kernel(std::shared_ptr<const ModuleState> module, size_t index)
    : m_module(std::move(module)),
      m_index(index)
{
}

const std::string& Kernel::GetName() const
{
    if (IsGeneric())
        return RequireGeneric().name;
    return m_module->compiled.kernels[m_index].name;
}

const std::array<uint32_t, 3>& Kernel::GetBlockShape() const
{
    if (IsGeneric())
        return RequireGeneric().block_shape;
    return m_module->compiled.kernels[m_index].block_shape;
}

bool Kernel::IsGeneric() const
{
    return m_index >= m_module->codes.size();
}

bool Kernel::IsDifferentiable() const
{
    return !IsGeneric() && m_module->compiled.kernels[m_index].is_differentiable;
}

const std::vector<std::string>& Kernel::GetTypeParameters() const
{
    static const std::vector<std::string> none;
    return IsGeneric() ? RequireGeneric().type_parameters : none;
}

const std::vector<KernelParameter>& Kernel::GetParameters() const
{
    if (IsGeneric())
        throw ArgumentError(
            "{} is generic, specialize it to learn the layout of its parameters", GetName()
        );
    return m_module->parameters[m_index];
}

const KernelCode& Kernel::GetCode() const
{
    if (IsGeneric())
        throw ArgumentError("{} is generic, specialize it before launching it", GetName());
    return m_module->codes[m_index];
}

std::vector<std::string> Kernel::InferTypeArguments(
    const std::vector<ParameterType>& argument_types
) const
{
    const GenericKernelSignature& signature = RequireGeneric();
    if (argument_types.size() != signature.parameters.size())
        throw ArgumentError(
            "{} takes {} arguments but was given {}",
            signature.name,
            signature.parameters.size(),
            argument_types.size()
        );

    std::map<std::string, InferredType> inferred;
    for (const bool from_values : {false, true})
    {
        std::map<std::string, InferredType> found_here;
        for (size_t index = 0; index < argument_types.size(); ++index)
        {
            const GenericParameter& parameter = signature.parameters[index];
            const bool is_value = parameter.kind == ParameterKind::Value;
            const bool is_settled = inferred.count(parameter.type_parameter) != 0;
            if (parameter.type_parameter.empty() || is_value != from_values || is_settled)
                continue;

            const std::string type = NameTypeArgument(parameter.kind, argument_types[index]);
            const auto [found, is_new] =
                found_here.emplace(parameter.type_parameter, InferredType{type, parameter.name});
            if (!is_new && found->second.type != type)
                throw ArgumentError(
                    "{} infers {} as {} from {} but as {} from {}",
                    signature.name,
                    parameter.type_parameter,
                    found->second.type,
                    found->second.parameter,
                    type,
                    parameter.name
                );
        }
        inferred.insert(found_here.begin(), found_here.end());
    }

    std::vector<std::string> type_arguments;
    for (const std::string& type_parameter : signature.type_parameters)
    {
        const auto found = inferred.find(type_parameter);
        if (found == inferred.end())
            throw ArgumentError(
                "{} cannot infer {} from its arguments, specialize it with explicit type "
                "arguments",
                signature.name,
                type_parameter
            );
        type_arguments.push_back(found->second.type);
    }
    return type_arguments;
}

Kernel Kernel::Specialize(const std::vector<std::string>& type_arguments) const
{
    const GenericKernelSignature& signature = RequireGeneric();
    std::vector<std::string> specialization = {signature.name};
    specialization.insert(specialization.end(), type_arguments.begin(), type_arguments.end());

    const std::lock_guard<std::mutex> lock(m_module->derived_mutex);
    const auto found = m_module->specializations.find(specialization);
    if (found != m_module->specializations.end())
        return Kernel(found->second, 0);

    const uint64_t key = MakeSpecializationKey(m_module->key, signature.name, type_arguments);
    const SlangModuleIr ir = {m_module->name, m_module->compiled.ir};
    CompiledModule compiled =
        CompileOrLoadSpecialization({ir, signature.name, type_arguments}, key);
    const auto state = std::make_shared<const ModuleState>(
        m_module->name + "." + signature.name,
        key,
        ModuleSource{m_module->source.slang, WriteTypeArguments(type_arguments)},
        std::move(compiled)
    );
    m_module->specializations.emplace(specialization, state);
    return Kernel(state, 0);
}

Kernel Kernel::GetBackward() const
{
    if (IsGeneric())
        throw ArgumentError("{} is generic, specialize it before differentiating it", GetName());
    if (!IsDifferentiable())
        throw ArgumentError(
            "{} has no backward kernel, mark it [Differentiable] to get one", GetName()
        );

    const std::lock_guard<std::mutex> lock(m_module->derived_mutex);
    const auto found = m_module->backward_kernels.find(m_index);
    if (found != m_module->backward_kernels.end())
        return Kernel(found->second, 0);

    const CompiledKernel kernel = FixTypeArguments(*m_module, m_index);
    const std::shared_ptr<const ModuleState> state = CompileDerivedKernel(
        m_module->name,
        MakeBackwardSource(m_module->source.slang, {kernel}),
        kernel.name + backward_suffix
    );
    m_module->backward_kernels.emplace(m_index, state);
    return Kernel(state, 0);
}

std::optional<Kernel> Kernel::FindDeterministicKernel() const
{
    if (IsGeneric())
        throw ArgumentError("{} is generic, specialize it before launching it", GetName());

    const std::lock_guard<std::mutex> lock(m_module->derived_mutex);
    std::shared_ptr<const ModuleState>& derived = m_module->deterministic_kernels[m_index];
    if (!derived)
    {
        const CompiledKernel original = FixTypeArguments(*m_module, m_index);
        derived = CompileDerivedKernel(
            m_module->name,
            MakeDeterministicSource(m_module->source.slang, {original}),
            original.name + deterministic_suffix
        );
    }

    const Kernel kernel(derived, 0);
    const std::vector<KernelParameter>& parameters = kernel.GetParameters();
    const bool appends =
        std::any_of(parameters.begin(), parameters.end(), [](const KernelParameter& parameter) {
            return parameter.type.kind == ParameterKind::AppendArray;
        });
    const bool defers_adds = kernel.GetCode().uses_reports;
    return appends || defers_adds ? std::optional<Kernel>(kernel) : std::nullopt;
}

const GenericKernelSignature& Kernel::RequireGeneric() const
{
    if (!IsGeneric())
        throw ArgumentError("{} is not generic, so it takes no type arguments", GetName());
    return m_module->compiled.generic_kernels[m_index - m_module->codes.size()];
}

Module::Module(
    const std::string& source,
    std::vector<std::filesystem::path> include_directories,
    const std::string& name,
    const std::vector<DataType>& structs
)
    : m_state(CompileModuleState(
          name,
          {"module.slang",
           DeclareStructs(structs) + source,
           std::move(include_directories),
           ListModeMacros()}
      ))
{
}

const std::string& Module::GetName() const
{
    return m_state->name;
}

std::vector<Kernel> Module::GetKernels() const
{
    const size_t count = m_state->codes.size() + m_state->compiled.generic_kernels.size();
    std::vector<Kernel> kernels;
    for (size_t index = 0; index < count; ++index)
        kernels.push_back(Kernel(m_state, index));
    return kernels;
}

Kernel Module::GetKernel(const std::string& name) const
{
    for (const Kernel& kernel : GetKernels())
    {
        if (kernel.GetName() == name)
            return kernel;
    }
    throw ArgumentError("The module has no kernel named {}", name);
}

}  // namespace chrono_compute

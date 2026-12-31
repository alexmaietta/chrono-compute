// SPDX-License-Identifier: BSD-3-Clause

#include "chrono_compute/runtime/compiler/SlangCompiler.h"

#include <algorithm>
#include <functional>
#include <iterator>
#include <optional>
#include <string>
#include <utility>

#include "chrono_compute/runtime/compiler/DerivedSource.h"
#include "chrono_compute/runtime/compiler/KernelReflection.h"
#include "chrono_compute/runtime/compiler/ProgramCompiler.h"
#include "chrono_compute/runtime/compiler/SlangSession.h"
#include "chrono_compute/runtime/core/Error.h"

namespace chrono_compute {

namespace {

std::vector<slang::IComponentType*> ListParts(
    slang::IModule& module,
    const std::vector<Slang::ComPtr<slang::IEntryPoint>>& kernels
)
{
    std::vector<slang::IComponentType*> parts = {&module};
    for (const Slang::ComPtr<slang::IEntryPoint>& kernel : kernels)
        parts.push_back(kernel);
    return parts;
}

ComposedPrograms ComposePlainKernels(const SlangSession& session, slang::IModule& module)
{
    const std::vector<Slang::ComPtr<slang::IEntryPoint>> plain = session.ListPlainKernels(module);
    if (plain.empty())
        return {};
    if (session.GetTarget() != SlangTarget::Metal)
        return {session.Compose(ListParts(module, plain))};

    ComposedPrograms programs;
    for (const Slang::ComPtr<slang::IEntryPoint>& kernel : plain)
        programs.push_back(session.Compose({&module, kernel}));
    return programs;
}

void AddGenericKernels(
    const SlangSession& session,
    slang::IModule& module,
    CompiledModule& compiled
)
{
    const std::vector<Slang::ComPtr<slang::IEntryPoint>> generic =
        session.ListGenericKernels(module);
    if (generic.empty())
        return;

    compiled.generic_kernels =
        ReflectGenericKernels(session.FindLayout(*session.Compose(ListParts(module, generic))));
    compiled.ir = session.Serialize(module);
}

void AppendMissingStructs(std::vector<StructLayout>& structs, const std::vector<StructLayout>& more)
{
    for (const StructLayout& layout : more)
    {
        const bool is_known =
            std::any_of(structs.begin(), structs.end(), [&](const StructLayout& known) {
                return known.cpp_name == layout.cpp_name;
            });
        if (!is_known)
            structs.push_back(layout);
    }
}

bool IncludesAtomics(const CompiledModule& module)
{
    return std::any_of(
        module.dependencies.begin(),
        module.dependencies.end(),
        [](const std::filesystem::path& dependency) {
            return dependency.filename() == "AtomicOperations.slang" ||
                   dependency.filename() == "AppendArrayView.h";
        }
    );
}

struct GenericModule {
    std::vector<CompiledKernel> kernels;
    std::vector<StructLayout> structs;
    std::string ir;
};

struct DerivedModules {
    std::vector<CompiledModule> modules;
    GenericModule generic;
    std::vector<std::filesystem::path> dependencies;
};

struct DerivedVariants {
    const DerivedModules& backward;
    const DerivedModules& deterministic;
    const DerivedModules& deterministic_backward;
};

GenericModule ReflectGenerics(const SlangSession& session, slang::IModule& module)
{
    const std::vector<Slang::ComPtr<slang::IEntryPoint>> kernels =
        session.ListGenericKernels(module);
    if (kernels.empty())
        return {};

    const Slang::ComPtr<slang::IComponentType> program =
        session.Compose(ListParts(module, kernels));
    slang::ProgramLayout& layout = session.FindLayout(*program);
    ModuleReflection reflection = ReflectModule(layout);
    for (CompiledKernel& kernel : reflection.kernels)
        kernel.type_parameters = ReflectTypeParameters(layout, kernel.name);
    return {
        std::move(reflection.kernels), std::move(reflection.structs), session.Serialize(module)
    };
}

using InspectModule = std::function<void(const SlangSession&, slang::IModule&)>;

slang::IModule& LoadAndInspect(
    const SlangSession& session,
    const SlangSource& source,
    const InspectModule& inspect
)
{
    slang::IModule& module =
        session.LoadSource(source.path.stem().u8string(), source.path, source.text);
    if (session.GetTarget() == SlangTarget::Spirv)
        inspect(session, module);
    return module;
}

CompiledModule CompileForward(
    ProgramSource program,
    const SlangSource& source,
    const InspectModule& inspect
)
{
    program.compose = [&](const SlangSession& session) {
        slang::IModule& module = LoadAndInspect(session, source, inspect);
        return std::vector<ComposedPrograms>{ComposePlainKernels(session, module)};
    };
    return CompilePrograms(program).front();
}

DerivedModules CompileDerived(
    ProgramSource program,
    const SlangSource& source,
    const std::vector<std::string>& kernels
)
{
    DerivedModules derived;
    program.compose = [&](const SlangSession& session) {
        slang::IModule& module = LoadAndInspect(
            session, source, [&](const SlangSession& inspected, slang::IModule& loaded) {
                derived.generic = ReflectGenerics(inspected, loaded);
            }
        );
        derived.dependencies = session.ListDependencies();

        std::vector<ComposedPrograms> composed;
        for (const std::string& kernel : kernels)
            composed.push_back({session.Compose({&module, session.FindKernel(module, kernel)})});
        return composed;
    };
    derived.modules = CompilePrograms(program);
    return derived;
}

std::vector<std::string> NamePlainKernels(
    const std::vector<CompiledKernel>& kernels,
    const char* suffix
)
{
    std::vector<std::string> names;
    for (const CompiledKernel& kernel : kernels)
        if (kernel.type_parameters.declaration.empty())
            names.push_back(kernel.name + suffix);
    return names;
}

std::vector<CompiledKernel> ListDifferentiable(
    const CompiledModule& module,
    const GenericModule& generic
)
{
    std::vector<CompiledKernel> kernels;
    for (const std::vector<CompiledKernel>* group : {&module.kernels, &generic.kernels})
        std::copy_if(
            group->begin(),
            group->end(),
            std::back_inserter(kernels),
            [](const CompiledKernel& kernel) { return kernel.is_differentiable; }
        );
    return kernels;
}

std::vector<CompiledKernel> ListVarying(
    const std::vector<CompiledModule>& modules,
    const GenericModule& generic,
    bool includes_atomics
)
{
    std::vector<CompiledKernel> kernels;
    for (const CompiledModule& module : modules)
        std::copy_if(
            module.kernels.begin(),
            module.kernels.end(),
            std::back_inserter(kernels),
            DependsOnThreadOrder
        );
    if (includes_atomics)
        kernels.insert(kernels.end(), generic.kernels.begin(), generic.kernels.end());
    return kernels;
}

std::optional<CompiledModule> FindPlainVariant(
    const DerivedModules& derived,
    const std::string& name
)
{
    const auto found = std::find_if(
        derived.modules.begin(), derived.modules.end(), [&](const CompiledModule& module) {
            return module.kernels.front().name == name;
        }
    );
    return found == derived.modules.end() ? std::nullopt : std::optional<CompiledModule>(*found);
}

std::optional<GenericVariant> FindGenericVariant(
    const DerivedModules& derived,
    const std::string& name
)
{
    for (const CompiledKernel& kernel : derived.generic.kernels)
        if (kernel.name == name)
            return GenericVariant{name, HashSignature(kernel)};
    return std::nullopt;
}

template <typename Variants, typename Find>
Variants FindVariants(const DerivedVariants& derived, const std::string& kernel, const Find& find)
{
    const std::string backward = kernel + backward_suffix;
    return {
        find(derived.backward, backward),
        find(derived.deterministic, kernel + deterministic_suffix),
        find(derived.deterministic_backward, backward + deterministic_suffix)
    };
}

SpecializableModule AssembleVariants(
    CompiledModule module,
    GenericModule generic,
    const DerivedVariants& derived
)
{
    SpecializableModule specializable;
    for (const CompiledKernel& kernel : module.kernels)
        specializable.variants.push_back(
            FindVariants<CompiledVariants>(derived, kernel.name, FindPlainVariant)
        );
    for (const CompiledKernel& kernel : generic.kernels)
        specializable.generic_variants.push_back(
            FindVariants<GenericVariants>(derived, kernel.name, FindGenericVariant)
        );

    specializable.variant_ir = {
        derived.backward.generic.ir,
        derived.deterministic.generic.ir,
        derived.deterministic_backward.generic.ir
    };
    for (const DerivedModules* modules :
         {&derived.backward, &derived.deterministic, &derived.deterministic_backward})
        specializable.variant_dependencies.insert(
            specializable.variant_dependencies.end(),
            modules->dependencies.begin(),
            modules->dependencies.end()
        );

    AppendMissingStructs(module.structs, generic.structs);
    specializable.module = std::move(module);
    specializable.generic_layouts = std::move(generic.kernels);
    return specializable;
}

}  // namespace

MetalOutput ChoosePlatformMetalOutput()
{
#ifdef __APPLE__
    return MetalOutput::Source;
#else
    return MetalOutput::None;
#endif
}

SlangCompiler::SlangCompiler(MetalOutput metal_output)
    : m_metal_output(metal_output)
{
    if (SLANG_FAILED(slang::createGlobalSession(m_global.writeRef())))
        throw Error("Slang failed to start");
    m_global->setLanguagePrelude(SLANG_SOURCE_LANGUAGE_CUDA, "");
}

void SlangCompiler::SetFiles(std::vector<SourceFile> files)
{
    m_files = std::move(files);
}

std::string SlangCompiler::GetVersion() const
{
    return m_global->getBuildTagString();
}

CompiledModule SlangCompiler::Compile(const SlangSource& source) const
{
    CompiledModule generic;
    CompiledModule compiled = CompileForward(
        DescribeProgram(source), source, [&](const SlangSession& session, slang::IModule& module) {
            AddGenericKernels(session, module, generic);
        }
    );
    compiled.generic_kernels = std::move(generic.generic_kernels);
    compiled.ir = std::move(generic.ir);
    return compiled;
}

CompiledModule SlangCompiler::CompileKernel(
    const SlangSource& source,
    const std::string& kernel
) const
{
    return CompileDerived(DescribeProgram(source), source, {kernel}).modules.front();
}

SlangCallResult SlangCompiler::DescribeCall(const SlangSource& source, const SlangCall& call) const
{
    const SlangSession session(
        *m_global,
        SlangTarget::Spirv,
        source.path.u8string(),
        source.include_directories,
        source.macros,
        m_files
    );
    slang::IModule& module =
        session.LoadSource(source.path.stem().u8string(), source.path, source.text);
    slang::FunctionReflection& function = session.FindOverload(module, call);
    slang::TypeReflection* type = function.getReturnType();

    Slang::ComPtr<ISlangBlob> name;
    type->getFullName(name.writeRef());
    return {
        ReadBlob(name),
        DescribeMathElement(*module.getLayout()->getTypeLayout(type)),
        function.findModifier(slang::Modifier::Differentiable) != nullptr,
        session.ListDependencies()
    };
}

SpecializableModule SlangCompiler::CompileSpecializable(
    const SlangSource& source,
    DeterministicVariants deterministic
) const
{
    GenericModule generic;
    CompiledModule module = CompileForward(
        DescribeProgram(source), source, [&](const SlangSession& session, slang::IModule& loaded) {
            generic = ReflectGenerics(session, loaded);
        }
    );
    module.ir = generic.ir;

    const auto compile = [&](const SlangSource& derived,
                             const std::vector<CompiledKernel>& kernels,
                             const char* suffix) {
        return kernels.empty()
                   ? DerivedModules{}
                   : CompileDerived(
                         DescribeProgram(derived), derived, NamePlainKernels(kernels, suffix)
                     );
    };
    const std::vector<CompiledKernel> differentiable = ListDifferentiable(module, generic);
    const SlangSource backward_source = MakeBackwardSource(source, differentiable);
    const DerivedModules backward = compile(backward_source, differentiable, backward_suffix);

    DerivedModules ordered;
    DerivedModules ordered_backward;
    if (deterministic == DeterministicVariants::Build)
    {
        const auto compile_ordered = [&](const SlangSource& original,
                                         const std::vector<CompiledKernel>& kernels) {
            return compile(
                MakeDeterministicSource(original, kernels), kernels, deterministic_suffix
            );
        };
        const bool includes_atomics = IncludesAtomics(module);
        ordered = compile_ordered(source, ListVarying({module}, generic, includes_atomics));
        ordered_backward = compile_ordered(
            backward_source, ListVarying(backward.modules, backward.generic, includes_atomics)
        );
    }
    return AssembleVariants(
        std::move(module), std::move(generic), {backward, ordered, ordered_backward}
    );
}

CompiledModule SlangCompiler::Specialize(const SlangSpecialization& specialization) const
{
    const auto compose = [&](const SlangSession& session) {
        slang::IModule& module = session.LoadIr(specialization.module);
        const Slang::ComPtr<slang::IEntryPoint> kernel =
            session.FindKernel(module, specialization.kernel);
        return std::vector<ComposedPrograms>{
            {session.Specialize(module, *kernel, specialization.type_arguments)}
        };
    };
    const std::string label = specialization.module.name + "." + specialization.kernel;
    return CompilePrograms({*m_global, label, {}, {}, m_files, compose, m_metal_output}).front();
}

ProgramSource SlangCompiler::DescribeProgram(const SlangSource& source) const
{
    return {
        *m_global,
        source.path.u8string(),
        source.include_directories,
        source.macros,
        m_files,
        {},
        m_metal_output
    };
}

}  // namespace chrono_compute

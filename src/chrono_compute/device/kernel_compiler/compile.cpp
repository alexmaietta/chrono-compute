// SPDX-License-Identifier: BSD-3-Clause
#include "compile.h"

#include <algorithm>
#include <cstdio>
#include <fstream>
#include <iterator>
#include <string_view>

#include <fmt/format.h>
#include <slang-com-ptr.h>
#include <slang.h>

#include "chrono_compute/util/error.h"
#include "targets.h"

namespace chrono_compute::device::kernel_compiler {
namespace {

using Slang::ComPtr;

constexpr const char* kCudaPrelude = "#include \"slang-cuda-prelude.h\"\n";
constexpr const char* kCppPrelude = "#include \"slang-cpp-prelude.h\"\n";

struct ParamsLayout {
    std::string type;
    size_t bytes = 0;
    std::vector<uint32_t> pointerOffsets;
};

std::string ReadBlob(ISlangBlob* blob) {
    if (blob == nullptr) {
        return {};
    }
    return std::string(static_cast<const char*>(blob->getBufferPointer()), blob->getBufferSize());
}

void ReportWarnings(ISlangBlob* diagnostics) {
    const std::string text = ReadBlob(diagnostics);
    if (!text.empty()) {
        std::fputs(text.c_str(), stderr);
    }
}

[[noreturn]] void Fail(std::string_view what, ISlangBlob* diagnostics) {
    throw util::Error(fmt::format("{}\n{}", what, ReadBlob(diagnostics)));
}

std::string ReadSource(const std::filesystem::path& source) {
    std::ifstream file(source, std::ios::binary);
    if (!file) {
        throw util::Error(fmt::format("can't read {}", source.string()));
    }
    return std::string(std::istreambuf_iterator<char>(file), std::istreambuf_iterator<char>());
}

ComPtr<slang::IGlobalSession> CreateGlobalSession() {
    ComPtr<slang::IGlobalSession> global;
    if (SLANG_FAILED(slang::createGlobalSession(global.writeRef()))) {
        throw util::Error("Slang failed to start");
    }
    global->setLanguagePrelude(SLANG_SOURCE_LANGUAGE_CUDA, kCudaPrelude);
    global->setLanguagePrelude(SLANG_SOURCE_LANGUAGE_CPP, kCppPrelude);
    return global;
}

slang::CompilerOptionEntry IntOption(slang::CompilerOptionName name, int value) {
    slang::CompilerOptionEntry entry;
    entry.name = name;
    entry.value.kind = slang::CompilerOptionValueKind::Int;
    entry.value.intValue0 = value;
    return entry;
}

slang::CompilerOptionEntry TextOption(slang::CompilerOptionName name, const char* value) {
    slang::CompilerOptionEntry entry;
    entry.name = name;
    entry.value.kind = slang::CompilerOptionValueKind::String;
    entry.value.stringValue0 = value;
    return entry;
}

std::vector<std::string> ListSearchPaths(const Request& request) {
    std::vector<std::string> paths = {request.source.parent_path().string()};
    for (const std::filesystem::path& directory : request.includeDirectories) {
        paths.push_back(directory.string());
    }
    return paths;
}

std::vector<slang::CompilerOptionEntry> ListOptions(const Request& request,
                                                    const TargetTraits& traits, Determinism level) {
    std::vector<slang::CompilerOptionEntry> options;
    if (request.warningsAsErrors) {
        options.push_back(TextOption(slang::CompilerOptionName::WarningsAsErrors, "all"));
    }
    if (traits.usesVulkanLayout) {
        options.push_back(IntOption(slang::CompilerOptionName::VulkanUseEntryPointName, 1));
    }
    if (traits.usesVulkanLayout && level == Determinism::CrossBackend) {
        options.push_back(
            IntOption(slang::CompilerOptionName::DenormalModeFp32, SLANG_FP_DENORM_MODE_PRESERVE));
    }
    return options;
}

ComPtr<slang::ISession> CreateSession(slang::IGlobalSession& global, const Request& request,
                                      const TargetTraits& traits, Determinism level) {
    const std::vector<std::string> searchPaths = ListSearchPaths(request);
    std::vector<const char*> searchPathNames;
    for (const std::string& path : searchPaths) {
        searchPathNames.push_back(path.c_str());
    }

    const std::string determinism = std::to_string(uint32_t(level));
    const slang::PreprocessorMacroDesc macros[] = {
        {traits.define, "1"},
        {"CHRONO_COMPUTE_DETERMINISM", determinism.c_str()},
    };

    std::vector<slang::CompilerOptionEntry> options = ListOptions(request, traits, level);
    slang::TargetDesc target;
    target.format = traits.format;
    target.profile = traits.profile ? global.findProfile(traits.profile) : SLANG_PROFILE_UNKNOWN;
    target.forceGLSLScalarBufferLayout = traits.usesVulkanLayout;
    target.floatingPointMode = level == Determinism::CrossBackend
                                   ? SLANG_FLOATING_POINT_MODE_PRECISE
                                   : SLANG_FLOATING_POINT_MODE_DEFAULT;
    target.compilerOptionEntries = options.data();
    target.compilerOptionEntryCount = uint32_t(options.size());

    slang::SessionDesc description;
    description.targets = &target;
    description.targetCount = 1;
    description.defaultMatrixLayoutMode = SLANG_MATRIX_LAYOUT_COLUMN_MAJOR;
    description.preprocessorMacros = macros;
    description.preprocessorMacroCount = SlangInt(std::size(macros));
    description.searchPaths = searchPathNames.data();
    description.searchPathCount = SlangInt(searchPathNames.size());

    ComPtr<slang::ISession> session;
    if (SLANG_FAILED(global.createSession(description, session.writeRef()))) {
        throw util::Error(fmt::format("Slang can't open a {} session", traits.name));
    }
    return session;
}

slang::IModule* LoadModule(slang::ISession& session, const Request& request,
                           const std::string& source, const TargetTraits& traits) {
    const std::string name = request.source.stem().string();
    const std::string path = request.source.string();
    ComPtr<slang::IBlob> diagnostics;
    slang::IModule* module = session.loadModuleFromSourceString(
        name.c_str(), path.c_str(), source.c_str(), diagnostics.writeRef());
    if (module == nullptr) {
        Fail(fmt::format("{} doesn't compile for {}", path, traits.name), diagnostics);
    }
    ReportWarnings(diagnostics);
    return module;
}

std::vector<ComPtr<slang::IEntryPoint>> ListEntries(slang::IModule& module) {
    std::vector<ComPtr<slang::IEntryPoint>> entries;
    for (SlangInt32 i = 0; i < module.getDefinedEntryPointCount(); ++i) {
        ComPtr<slang::IEntryPoint> entry;
        module.getDefinedEntryPoint(i, entry.writeRef());
        entries.push_back(entry);
    }
    return entries;
}

ComPtr<slang::IComponentType> Link(slang::ISession& session, slang::IModule& module,
                                   const std::vector<ComPtr<slang::IEntryPoint>>& entries,
                                   std::string_view failure) {
    std::vector<slang::IComponentType*> parts = {&module};
    for (const ComPtr<slang::IEntryPoint>& entry : entries) {
        parts.push_back(entry.get());
    }

    ComPtr<slang::IComponentType> composite;
    ComPtr<slang::IComponentType> linked;
    ComPtr<slang::IBlob> diagnostics;
    if (SLANG_FAILED(session.createCompositeComponentType(
            parts.data(), SlangInt(parts.size()), composite.writeRef(), diagnostics.writeRef())) ||
        SLANG_FAILED(composite->link(linked.writeRef(), diagnostics.writeRef()))) {
        Fail(failure, diagnostics);
    }
    return linked;
}

std::string ReadCode(slang::IComponentType& linked, const TargetTraits& traits,
                     std::string_view failure) {
    ComPtr<slang::IBlob> code;
    ComPtr<slang::IBlob> diagnostics;
    const SlangResult result =
        traits.compilesPerEntry
            ? linked.getEntryPointCode(0, 0, code.writeRef(), diagnostics.writeRef())
            : linked.getTargetCode(0, code.writeRef(), diagnostics.writeRef());
    if (SLANG_FAILED(result)) {
        Fail(failure, diagnostics);
    }
    ReportWarnings(diagnostics);
    return ReadBlob(code);
}

std::string ReadReflection(slang::IComponentType& linked, std::string_view failure) {
    ComPtr<slang::IBlob> diagnostics;
    slang::ProgramLayout* layout = linked.getLayout(0, diagnostics.writeRef());
    ComPtr<slang::IBlob> json;
    if (layout == nullptr || SLANG_FAILED(layout->toJson(json.writeRef()))) {
        Fail(failure, diagnostics);
    }
    return ReadBlob(json);
}

std::string QualifiedName(slang::TypeReflection& type) {
    ComPtr<ISlangBlob> name;
    type.getFullName(name.writeRef());
    std::string qualified = "::";
    for (const char character : ReadBlob(name)) {
        qualified += character == '.' ? std::string("::") : std::string(1, character);
    }
    return qualified;
}

void CollectPointers(slang::TypeLayoutReflection& type, size_t base,
                     std::vector<uint32_t>& offsets) {
    using Kind = slang::TypeReflection::Kind;
    switch (type.getKind()) {
        case Kind::Pointer:
            offsets.push_back(uint32_t(base));
            return;
        case Kind::Struct:
            for (unsigned i = 0; i < type.getFieldCount(); ++i) {
                slang::VariableLayoutReflection* field = type.getFieldByIndex(i);
                CollectPointers(*field->getTypeLayout(),
                                base + field->getOffset(slang::ParameterCategory::Uniform),
                                offsets);
            }
            return;
        case Kind::Array: {
            const size_t stride = type.getElementStride(SLANG_PARAMETER_CATEGORY_UNIFORM);
            for (size_t i = 0; i < type.getElementCount(); ++i) {
                CollectPointers(*type.getElementTypeLayout(), base + i * stride, offsets);
            }
            return;
        }
        default:
            return;
    }
}

ParamsLayout FindParams(slang::EntryPointReflection& entry) {
    ParamsLayout found;
    for (unsigned i = 0; i < entry.getParameterCount(); ++i) {
        slang::VariableLayoutReflection* parameter = entry.getParameterByIndex(i);
        slang::TypeLayoutReflection* type = parameter->getTypeLayout();
        const bool isParams = parameter->getSemanticName() == nullptr &&
                              parameter->getCategory() == slang::ParameterCategory::Uniform &&
                              type->getKind() == slang::TypeReflection::Kind::Struct;
        if (!isParams) {
            continue;
        }
        if (!found.type.empty()) {
            throw util::Error(fmt::format("{} takes more than one uniform struct, but kernels "
                                          "take a single params struct",
                                          entry.getName()));
        }

        const size_t size = type->getSize(slang::ParameterCategory::Uniform);
        const size_t alignment =
            std::max<size_t>(type->getAlignment(slang::ParameterCategory::Uniform), 1);
        found = {
            QualifiedName(*type->getType()), (size + alignment - 1) / alignment * alignment, {}};
        CollectPointers(*type, 0, found.pointerOffsets);
    }
    return found;
}

Size3 ReadGroupSize(slang::EntryPointReflection& entry) {
    SlangUInt sizes[3] = {1, 1, 1};
    entry.getComputeThreadGroupSize(3, sizes);
    return {uint32_t(sizes[0]), uint32_t(sizes[1]), uint32_t(sizes[2])};
}

void MergeParams(slang::ProgramLayout& layout, const TargetTraits& traits,
                 std::vector<EntryParams>& entries) {
    for (SlangUInt i = 0; i < layout.getEntryPointCount(); ++i) {
        slang::EntryPointReflection* entry = layout.getEntryPointByIndex(i);
        const ParamsLayout params = FindParams(*entry);
        const std::string_view name = entry->getName();
        auto found = std::find_if(entries.begin(), entries.end(),
                                  [&](const EntryParams& known) { return known.entry == name; });
        if (found == entries.end()) {
            found = entries.insert(
                entries.end(),
                EntryParams{std::string(name), params.type, ReadGroupSize(*entry), {}, {}});
        }

        EntryParams& merged = *found;
        if (merged.type != params.type) {
            throw util::Error(fmt::format("{} takes {} on one target and {} on {}", merged.entry,
                                          merged.type, params.type, traits.name));
        }

        const bool sized =
            std::any_of(merged.sizes.begin(), merged.sizes.end(),
                        [&](const LayoutSize& size) { return size.target == traits.target; });
        if (traits.sharesHostLayout && !params.type.empty() && !sized) {
            merged.sizes.push_back({traits.target, params.bytes});
            merged.pointerOffsets = params.pointerOffsets;
        }
    }
}

void CompileTarget(slang::IGlobalSession& global, const Request& request, const std::string& source,
                   KernelTarget target, Determinism level, CompiledModule& compiled) {
    const TargetTraits& traits = DescribeTarget(target);
    ComPtr<slang::ISession> session = CreateSession(global, request, traits, level);
    slang::IModule* module = LoadModule(*session, request, source, traits);
    for (SlangInt32 i = 0; i < module->getDependencyFileCount(); ++i) {
        compiled.dependencies.insert(module->getDependencyFilePath(i));
    }

    const auto emit = [&](const std::vector<ComPtr<slang::IEntryPoint>>& entries,
                          std::string entry) {
        const std::string failure = fmt::format(
            "{}{}{} doesn't compile for {}, guard it with CHRONO_COMPUTE_TARGET_ checks to leave "
            "it out",
            request.source.string(), entry.empty() ? "" : ": ", entry, traits.name);
        ComPtr<slang::IComponentType> linked = Link(*session, *module, entries, failure);
        compiled.codes.push_back({target, level, std::move(entry),
                                  ReadCode(*linked, traits, failure),
                                  ReadReflection(*linked, failure)});
        MergeParams(*linked->getLayout(), traits, compiled.entries);
    };

    const std::vector<ComPtr<slang::IEntryPoint>> entries = ListEntries(*module);
    if (entries.empty()) {
        return;
    }
    if (!traits.compilesPerEntry) {
        emit(entries, "");
        return;
    }
    for (const ComPtr<slang::IEntryPoint>& entry : entries) {
        emit({entry}, entry->getFunctionReflection()->getName());
    }
}

} // namespace

CompiledModule CompileModule(const Request& request) {
    ComPtr<slang::IGlobalSession> global = CreateGlobalSession();
    const std::string source = ReadSource(request.source);

    CompiledModule compiled;
    for (const KernelTarget target : request.targets) {
        for (const Determinism level : request.levels) {
            CompileTarget(*global, request, source, target, level, compiled);
        }
    }
    return compiled;
}

} // namespace chrono_compute::device::kernel_compiler

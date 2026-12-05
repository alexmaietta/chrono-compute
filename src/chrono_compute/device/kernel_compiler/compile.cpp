// SPDX-License-Identifier: BSD-3-Clause
#include "compile.h"

#include <cstdio>
#include <fstream>
#include <iterator>
#include <string>
#include <string_view>
#include <vector>

#include <fmt/format.h>
#include <slang-com-ptr.h>
#include <slang.h>

#include "chrono_compute/util/error.h"
#include "reflect.h"
#include "targets.h"

namespace chrono_compute::device::kernel_compiler {
namespace {

using Slang::ComPtr;

struct Unit {
    slang::ISession& session;
    slang::IModule& module;
    const TargetProfile& profile;
    Determinism level;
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
    global->setLanguagePrelude(SLANG_SOURCE_LANGUAGE_CUDA, "");
    global->setLanguagePrelude(SLANG_SOURCE_LANGUAGE_CPP, "");
    return global;
}

slang::CompilerOptionEntry IntOption(SlangOption option) {
    slang::CompilerOptionEntry entry;
    entry.name = option.name;
    entry.value.kind = slang::CompilerOptionValueKind::Int;
    entry.value.intValue0 = option.value;
    return entry;
}

std::vector<slang::CompilerOptionEntry>
ListTargetOptions(slang::IGlobalSession& global, const TargetProfile& profile, Determinism level) {
    std::vector<slang::CompilerOptionEntry> options;
    for (const char* capability : profile.capabilities) {
        options.push_back(IntOption(
            {slang::CompilerOptionName::Capability, int(global.findCapability(capability))}));
    }
    for (const SlangOption& option : profile.options) {
        options.push_back(IntOption(option));
    }
    if (level == Determinism::CrossBackend) {
        for (const SlangOption& option : profile.crossBackendOptions) {
            options.push_back(IntOption(option));
        }
    }
    return options;
}

std::vector<slang::CompilerOptionEntry> ListSessionOptions(const Request& request) {
    if (!request.warningsAsErrors) {
        return {};
    }

    slang::CompilerOptionEntry warnings;
    warnings.name = slang::CompilerOptionName::WarningsAsErrors;
    warnings.value.kind = slang::CompilerOptionValueKind::String;
    warnings.value.stringValue0 = "all";
    return {warnings};
}

std::vector<slang::PreprocessorMacroDesc> ListMacros(const TargetProfile& profile,
                                                     const std::string& determinism) {
    std::vector<slang::PreprocessorMacroDesc> macros = {
        {"CHRONO_COMPUTE_DETERMINISM", determinism.c_str()}};
    for (const char* define : profile.defines) {
        macros.push_back({define, "1"});
    }
    return macros;
}

ComPtr<slang::ISession> CreateSession(slang::IGlobalSession& global, const Request& request,
                                      const TargetProfile& profile, Determinism level) {
    std::vector<std::string> searchPaths = {request.source.parent_path().string()};
    for (const std::filesystem::path& directory : request.includeDirectories) {
        searchPaths.push_back(directory.string());
    }
    std::vector<const char*> searchPathNames;
    searchPathNames.reserve(searchPaths.size());
    for (const std::string& path : searchPaths) {
        searchPathNames.push_back(path.c_str());
    }

    const std::string determinism = std::to_string(uint32_t(level));
    const std::vector<slang::PreprocessorMacroDesc> macros = ListMacros(profile, determinism);
    std::vector<slang::CompilerOptionEntry> targetOptions =
        ListTargetOptions(global, profile, level);
    std::vector<slang::CompilerOptionEntry> sessionOptions = ListSessionOptions(request);

    slang::TargetDesc target;
    target.format = profile.format;
    target.profile = profile.profile ? global.findProfile(profile.profile) : SLANG_PROFILE_UNKNOWN;
    target.floatingPointMode = level == Determinism::CrossBackend
                                   ? SLANG_FLOATING_POINT_MODE_PRECISE
                                   : SLANG_FLOATING_POINT_MODE_DEFAULT;
    target.compilerOptionEntries = targetOptions.data();
    target.compilerOptionEntryCount = uint32_t(targetOptions.size());

    slang::SessionDesc description;
    description.targets = &target;
    description.targetCount = 1;
    description.defaultMatrixLayoutMode = SLANG_MATRIX_LAYOUT_COLUMN_MAJOR;
    description.preprocessorMacros = macros.data();
    description.preprocessorMacroCount = SlangInt(macros.size());
    description.searchPaths = searchPathNames.data();
    description.searchPathCount = SlangInt(searchPathNames.size());
    description.compilerOptionEntries = sessionOptions.data();
    description.compilerOptionEntryCount = uint32_t(sessionOptions.size());

    ComPtr<slang::ISession> session;
    if (SLANG_FAILED(global.createSession(description, session.writeRef()))) {
        throw util::Error(fmt::format("Slang can't open a {} session", profile.name));
    }
    return session;
}

slang::IModule& LoadModule(slang::ISession& session, const Request& request,
                           const std::string& source, const TargetProfile& profile) {
    const std::string name = request.source.stem().string();
    const std::string path = request.source.string();
    ComPtr<slang::IBlob> diagnostics;
    slang::IModule* module = session.loadModuleFromSourceString(
        name.c_str(), path.c_str(), source.c_str(), diagnostics.writeRef());
    if (module == nullptr) {
        Fail(fmt::format("{} doesn't compile for {}", path, profile.name), diagnostics);
    }
    ReportWarnings(diagnostics);
    return *module;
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

ComPtr<slang::IComponentType> Link(const Unit& unit,
                                   const std::vector<ComPtr<slang::IEntryPoint>>& entries,
                                   std::string_view failure) {
    std::vector<slang::IComponentType*> parts = {&unit.module};
    for (const ComPtr<slang::IEntryPoint>& entry : entries) {
        parts.push_back(entry.get());
    }

    ComPtr<slang::IComponentType> composite;
    ComPtr<slang::IComponentType> linked;
    ComPtr<slang::IBlob> diagnostics;
    if (SLANG_FAILED(unit.session.createCompositeComponentType(
            parts.data(), SlangInt(parts.size()), composite.writeRef(), diagnostics.writeRef())) ||
        SLANG_FAILED(composite->link(linked.writeRef(), diagnostics.writeRef()))) {
        Fail(failure, diagnostics);
    }
    return linked;
}

std::string ReadCode(slang::IComponentType& linked, CodeUnit unit, std::string_view failure) {
    ComPtr<slang::IBlob> code;
    ComPtr<slang::IBlob> diagnostics;
    const SlangResult result =
        unit == CodeUnit::Entry
            ? linked.getEntryPointCode(0, 0, code.writeRef(), diagnostics.writeRef())
            : linked.getTargetCode(0, code.writeRef(), diagnostics.writeRef());
    if (SLANG_FAILED(result)) {
        Fail(failure, diagnostics);
    }
    ReportWarnings(diagnostics);
    return ReadBlob(code);
}

CompiledCode CompileCode(const Unit& unit, const std::vector<ComPtr<slang::IEntryPoint>>& entries,
                         std::string_view failure) {
    ComPtr<slang::IComponentType> linked = Link(unit, entries, failure);
    std::string bytes(unit.profile.prelude);
    bytes += ReadCode(*linked, unit.profile.unit, failure);

    ComPtr<slang::IBlob> diagnostics;
    slang::ProgramLayout* layout = linked->getLayout(0, diagnostics.writeRef());
    if (layout == nullptr) {
        Fail(failure, diagnostics);
    }
    return {unit.profile.target, unit.level, std::move(bytes), ReflectEntries(*layout)};
}

std::string DescribeFailure(const Request& request, std::string_view entry,
                            const TargetProfile& profile) {
    return fmt::format(
        "{}{}{} doesn't compile for {}, guard it with CHRONO_COMPUTE_TARGET_ checks to leave it "
        "out",
        request.source.string(), entry.empty() ? "" : ": ", entry, profile.name);
}

void CompileTarget(slang::IGlobalSession& global, const Request& request, const std::string& source,
                   const TargetProfile& profile, Determinism level, CompiledModule& compiled) {
    ComPtr<slang::ISession> session = CreateSession(global, request, profile, level);
    slang::IModule& module = LoadModule(*session, request, source, profile);
    for (SlangInt32 i = 0; i < module.getDependencyFileCount(); ++i) {
        compiled.dependencies.insert(module.getDependencyFilePath(i));
    }

    const Unit unit{*session, module, profile, level};
    const std::vector<ComPtr<slang::IEntryPoint>> entries = ListEntries(module);
    if (entries.empty()) {
        return;
    }
    if (profile.unit == CodeUnit::Module) {
        compiled.codes.push_back(CompileCode(unit, entries, DescribeFailure(request, "", profile)));
        return;
    }
    for (const ComPtr<slang::IEntryPoint>& entry : entries) {
        const std::string_view name = entry->getFunctionReflection()->getName();
        compiled.codes.push_back(
            CompileCode(unit, {entry}, DescribeFailure(request, name, profile)));
    }
}

} // namespace

CompiledModule CompileModule(const Request& request) {
    ComPtr<slang::IGlobalSession> global = CreateGlobalSession();
    const std::string source = ReadSource(request.source);

    CompiledModule compiled;
    for (const KernelTarget target : request.targets) {
        for (const Determinism level : request.levels) {
            CompileTarget(*global, request, source, DescribeTarget(target), level, compiled);
        }
    }
    return compiled;
}

} // namespace chrono_compute::device::kernel_compiler

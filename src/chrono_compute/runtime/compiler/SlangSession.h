// SPDX-License-Identifier: BSD-3-Clause

#pragma once

#include <filesystem>
#include <optional>
#include <string>
#include <vector>

#include <slang-com-ptr.h>
#include <slang.h>

#include "chrono_compute/runtime/compiler/SlangCompiler.h"
#include "chrono_compute/runtime/core/File.h"

namespace chrono_compute {

enum class SlangTarget { Spirv, Cuda, Metal };

class OverlayFileSystem : public ISlangFileSystem {
  public:
    explicit OverlayFileSystem(const std::vector<SourceFile>& files)
        : m_files(files)
    {
    }

    SLANG_NO_THROW SlangResult SLANG_MCALL
    queryInterface(SlangUUID const& uuid, void** object) override
    {
        *object = castAs(uuid);
        return *object ? SLANG_OK : SLANG_E_NO_INTERFACE;
    }

    SLANG_NO_THROW uint32_t SLANG_MCALL addRef() override
    {
        return 1;
    }

    SLANG_NO_THROW uint32_t SLANG_MCALL release() override
    {
        return 1;
    }

    SLANG_NO_THROW void* SLANG_MCALL castAs(const SlangUUID& guid) override
    {
        const bool is_implemented = guid == ISlangUnknown::getTypeGuid() ||
                                    guid == ISlangCastable::getTypeGuid() ||
                                    guid == ISlangFileSystem::getTypeGuid();
        return is_implemented ? static_cast<ISlangFileSystem*>(this) : nullptr;
    }

    SLANG_NO_THROW SlangResult SLANG_MCALL loadFile(char const* path, ISlangBlob** blob) override
    {
        const std::optional<std::string> text = ReadSource(path);
        if (!text)
            return SLANG_E_NOT_FOUND;

        *blob = slang_createBlob(text->data(), text->size());
        return SLANG_OK;
    }

    const std::vector<std::filesystem::path>& GetDiskFiles() const
    {
        return m_disk_files;
    }

  private:
    std::optional<SourceFile> FindFile(const std::filesystem::path& path) const
    {
        const std::string requested = path.generic_u8string();
        for (const SourceFile& file : m_files)
        {
            if (requested.size() < file.path.size())
                continue;

            const size_t start = requested.size() - file.path.size();
            const bool ends_with_file = requested.compare(start, file.path.size(), file.path) == 0;
            const bool starts_at_component = start == 0 || requested[start - 1] == '/';
            if (ends_with_file && starts_at_component)
                return file;
        }
        return std::nullopt;
    }

    std::optional<std::string> ReadSource(const std::filesystem::path& path)
    {
        if (const std::optional<SourceFile> file = FindFile(path))
            return std::string(file->text);

        std::optional<std::string> text = ReadFile(path);
        if (!text)
            return std::nullopt;

        const bool is_new =
            std::find(m_disk_files.begin(), m_disk_files.end(), path) == m_disk_files.end();
        if (is_new)
            m_disk_files.push_back(path);

        return text;
    }

    const std::vector<SourceFile>& m_files;
    std::vector<std::filesystem::path> m_disk_files;
};

std::string ReadBlob(ISlangBlob* blob);

class SlangSession {
  public:
    SlangSession(
        slang::IGlobalSession& global,
        SlangTarget target,
        std::string label,
        const std::vector<std::filesystem::path>& include_directories,
        const std::vector<std::string>& macros,
        const std::vector<SourceFile>& files
    );

    SlangSession(const SlangSession&) = delete;
    SlangSession& operator=(const SlangSession&) = delete;

    SlangTarget GetTarget() const;

    slang::IModule& LoadSource(
        const std::string& name,
        const std::filesystem::path& path,
        const std::string& text
    ) const;

    slang::IModule& LoadIr(const SlangModuleIr& ir) const;

    Slang::ComPtr<slang::IEntryPoint> FindKernel(
        slang::IModule& module,
        const std::string& name
    ) const;

    std::vector<Slang::ComPtr<slang::IEntryPoint>> ListKernels(slang::IModule& module) const;

    std::vector<Slang::ComPtr<slang::IEntryPoint>> ListGenericKernels(slang::IModule& module) const;

    std::vector<Slang::ComPtr<slang::IEntryPoint>> ListPlainKernels(slang::IModule& module) const;

    Slang::ComPtr<slang::IComponentType> Compose(
        const std::vector<slang::IComponentType*>& parts
    ) const;

    Slang::ComPtr<slang::IComponentType> Specialize(
        slang::IModule& module,
        slang::IEntryPoint& kernel,
        const std::vector<std::string>& type_arguments
    ) const;

    Slang::ComPtr<slang::IComponentType> Link(slang::IComponentType& component) const;

    Slang::ComPtr<ISlangBlob> GenerateCode(slang::IComponentType& program) const;

    Slang::ComPtr<ISlangBlob> GenerateKernelCode(
        slang::IComponentType& program,
        size_t index
    ) const;

    const std::vector<std::filesystem::path>& ListDependencies() const;

    slang::TypeReflection& FindType(slang::IModule& module, const std::string& name) const;

    slang::FunctionReflection& FindOverload(slang::IModule& module, const SlangCall& call) const;

    bool UsesReports(slang::IComponentType& program, size_t index) const;

    slang::ProgramLayout& FindLayout(slang::IComponentType& component) const;

    std::string Serialize(slang::IModule& module) const;

  private:
    static bool IsGeneric(slang::IEntryPoint& kernel);

    bool CanTargetRun(slang::IEntryPoint& kernel) const;

    void Require(bool succeeded, ISlangBlob* diagnostics) const;

    SlangTarget m_target;
    std::string m_label;
    OverlayFileSystem m_file_system;
    Slang::ComPtr<slang::ISession> m_session;
};

}  // namespace chrono_compute

// SPDX-License-Identifier: BSD-3-Clause

#pragma once

#include <filesystem>
#include <optional>
#include <string>
#include <string_view>
#include <vector>

#include <slang-com-ptr.h>
#include <slang.h>

#include "chrono_compute/runtime/compiler/CompiledModule.h"
#include "chrono_compute/runtime/core/File.h"
#include "chrono_compute/runtime/types/DataType.h"

namespace chrono_compute {

struct SlangSource {
    std::filesystem::path path;
    std::string text;
    std::vector<std::filesystem::path> include_directories;
    std::vector<std::string> macros;
};

struct SlangCall {
    std::string function;
    std::vector<std::string> argument_types;
};

struct SlangCallResult {
    std::string type;
    std::optional<DataType> dtype;
    bool is_differentiable;
    std::vector<std::filesystem::path> dependencies;
};

struct SlangModuleIr {
    std::string name;
    std::string_view compressed;
};

struct SlangSpecialization {
    SlangModuleIr module;
    std::string kernel;
    std::vector<std::string> type_arguments;
};

enum class MetalOutput { None, Source };

MetalOutput ChoosePlatformMetalOutput();

enum class DeterministicVariants { Build, Skip };

struct ProgramSource;

class SlangCompiler {
  public:
    explicit SlangCompiler(MetalOutput metal_output = ChoosePlatformMetalOutput());

    void SetFiles(std::vector<SourceFile> files);

    std::string GetVersion() const;
    CompiledModule Compile(const SlangSource& source) const;
    CompiledModule CompileKernel(const SlangSource& source, const std::string& kernel) const;
    SlangCallResult DescribeCall(const SlangSource& source, const SlangCall& call) const;
    SpecializableModule CompileSpecializable(
        const SlangSource& source,
        DeterministicVariants deterministic = DeterministicVariants::Build
    ) const;
    CompiledModule Specialize(const SlangSpecialization& specialization) const;

  private:
    ProgramSource DescribeProgram(const SlangSource& source) const;

    Slang::ComPtr<slang::IGlobalSession> m_global;
    std::vector<SourceFile> m_files;
    MetalOutput m_metal_output;
};

}  // namespace chrono_compute

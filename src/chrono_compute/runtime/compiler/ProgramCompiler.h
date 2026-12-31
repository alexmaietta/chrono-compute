// SPDX-License-Identifier: BSD-3-Clause

#pragma once

#include <filesystem>
#include <functional>
#include <string>
#include <vector>

#include <slang-com-ptr.h>
#include <slang.h>

#include "chrono_compute/runtime/compiler/CompiledModule.h"
#include "chrono_compute/runtime/compiler/SlangCompiler.h"
#include "chrono_compute/runtime/compiler/SlangSession.h"
#include "chrono_compute/runtime/core/File.h"

namespace chrono_compute {

using ComposedPrograms = std::vector<Slang::ComPtr<slang::IComponentType>>;
using ComposeModules = std::function<std::vector<ComposedPrograms>(const SlangSession&)>;

struct ProgramSource {
    slang::IGlobalSession& global;
    std::string label;
    std::vector<std::filesystem::path> include_directories;
    std::vector<std::string> macros;
    const std::vector<SourceFile>& files;
    ComposeModules compose;
    MetalOutput metal_output;

    SlangSession OpenSession(SlangTarget target) const
    {
        return SlangSession(global, target, label, include_directories, macros, files);
    }
};

std::vector<CompiledModule> CompilePrograms(const ProgramSource& source);

}  // namespace chrono_compute

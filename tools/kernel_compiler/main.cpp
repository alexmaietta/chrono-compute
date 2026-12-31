// SPDX-License-Identifier: BSD-3-Clause

#include <cstdlib>
#include <exception>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <iterator>
#include <string>
#include <string_view>
#include <vector>

#include "chrono_compute/runtime/compiler/KernelWriter.h"
#include "chrono_compute/runtime/compiler/SlangCompiler.h"
#include "chrono_compute/runtime/core/Error.h"

namespace cc = chrono_compute;

namespace {

struct CompilerOptions {
    std::filesystem::path source;
    std::filesystem::path output;
    std::filesystem::path depfile;
    std::string name_space;
    std::vector<std::filesystem::path> include_directories;
    std::vector<std::string> macros;
    cc::MetalOutput metal_output = cc::ChoosePlatformMetalOutput();
    cc::DeterministicVariants deterministic_variants = cc::DeterministicVariants::Build;
};

void RequireValue(const std::string& value, std::string_view option)
{
    if (value.empty())
        throw cc::ArgumentError("The kernel compiler needs --{}", option);
}

CompilerOptions ParseCompilerOptions(const std::vector<std::string_view>& arguments)
{
    CompilerOptions options;
    for (std::string_view argument : arguments)
    {
        const size_t equals = argument.find('=');
        const std::string_view option = argument.substr(0, equals);
        const std::string value(
            equals == std::string_view::npos ? "" : argument.substr(equals + 1)
        );

        if (option == "--source")
            options.source = value;
        else if (option == "--output")
            options.output = value;
        else if (option == "--depfile")
            options.depfile = value;
        else if (option == "--namespace")
            options.name_space = value;
        else if (option == "--include")
            options.include_directories.emplace_back(value);
        else if (option == "--define")
            options.macros.push_back(value);
        else if (option == "--metal")
            options.metal_output = cc::MetalOutput::Source;
        else if (option == "--skip-deterministic")
            options.deterministic_variants = cc::DeterministicVariants::Skip;
        else
            throw cc::ArgumentError("Unknown kernel compiler option {}", argument);
    }

    RequireValue(options.source.u8string(), "source");
    RequireValue(options.output.u8string(), "output");
    RequireValue(options.depfile.u8string(), "depfile");
    RequireValue(options.name_space, "namespace");
    return options;
}

std::string ReadTextFile(const std::filesystem::path& path)
{
    std::ifstream file(path, std::ios::binary);
    if (!file)
        throw cc::ArgumentError("Could not open {}", path.u8string());
    return std::string(std::istreambuf_iterator<char>(file), {});
}

void WriteTextFile(const std::filesystem::path& path, const std::string& text)
{
    std::ofstream file(path);
    file << text;
    if (!file)
        throw cc::Error("Could not write {}", path.u8string());
}

void WriteMetalSources(const CompilerOptions& options, const cc::CompiledModule& module)
{
    if (options.metal_output == cc::MetalOutput::None)
        return;

    const std::string stem = options.source.stem().u8string();
    for (const std::vector<cc::CompiledKernel>* group : {&module.kernels, &module.shaders})
    {
        for (const cc::CompiledKernel& kernel : *group)
        {
            WriteTextFile(
                options.output.parent_path() / (stem + "_" + kernel.name + ".metal"),
                kernel.metal.source
            );
            if (kernel.metal.source.empty())
                std::cerr << "note: " << kernel.name << " has no Metal version\n"
                          << kernel.metal.diagnostics << "\n";
        }
    }
}

void WriteVariantSource(const CompilerOptions& options, const cc::CompiledModule& variant)
{
    const std::string& kernel = variant.kernels.front().name;
    WriteTextFile(
        options.output.parent_path() / (options.source.stem().u8string() + "_" + kernel + ".cu"),
        variant.cuda_source
    );
    if (!variant.cuda_diagnostics.empty())
        std::cerr << "warning: " << kernel << " has no CUDA version\n"
                  << variant.cuda_diagnostics << "\n";
}

}  // namespace

int main(int argument_count, char** arguments)
{
    try
    {
        const CompilerOptions options =
            ParseCompilerOptions({arguments + 1, arguments + argument_count});
        const cc::SlangSource source = {
            options.source,
            ReadTextFile(options.source),
            options.include_directories,
            options.macros
        };
        const cc::KernelHeaderOptions header = {
            options.name_space, options.source.stem().u8string(), options.include_directories
        };

        const cc::SpecializableModule specializable =
            cc::SlangCompiler(options.metal_output)
                .CompileSpecializable(source, options.deterministic_variants);
        WriteTextFile(options.output, cc::MakeKernelHeader(specializable, header));
        WriteTextFile(
            std::filesystem::path(options.output).replace_extension(".cpp"),
            cc::MakeKernelSource(specializable, header, options.output)
        );
        WriteTextFile(
            std::filesystem::path(options.output).replace_extension(".cu"),
            specializable.module.cuda_source
        );
        WriteMetalSources(options, specializable.module);
        std::vector<std::filesystem::path> dependencies = specializable.module.dependencies;
        dependencies.insert(
            dependencies.end(),
            specializable.variant_dependencies.begin(),
            specializable.variant_dependencies.end()
        );
        for (const cc::CompiledVariants& variants : specializable.variants)
        {
            for (const cc::CompiledModule& variant : variants.List())
            {
                WriteVariantSource(options, variant);
                WriteMetalSources(options, variant);
            }
        }
        WriteTextFile(options.depfile, cc::MakeDependencyFile(options.output, dependencies));
        return EXIT_SUCCESS;
    }
    catch (const std::exception& error)
    {
        std::cerr << error.what() << "\n";
        return EXIT_FAILURE;
    }
}

// SPDX-License-Identifier: BSD-3-Clause

#include "chrono_compute/runtime/backends/cpu/CpuCompiler.h"

#include <array>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <fstream>

#include "EmbeddedCpuPrelude.h"
#include "chrono_compute/runtime/core/Error.h"
#include "chrono_compute/runtime/core/File.h"
#include "chrono_compute/runtime/core/TemporaryFolder.h"

namespace chrono_compute {

namespace {

#if defined(_WIN32)

constexpr const char* default_compiler = "clang++";
constexpr const char* empty_file = "NUL";
constexpr const char* compile_options =
    " -std=c++17 -O3 -march=native -shared "
    "-D_ALLOW_COMPILER_AND_STL_VERSION_MISMATCH " CHRONO_COMPUTE_CPU_KERNEL_OPTIONS;

FILE* OpenPipe(const std::string& command)
{
    return _popen(("\"" + command + "\"").c_str(), "r");
}

int ClosePipe(FILE* pipe)
{
    return _pclose(pipe);
}

std::string Quote(const std::filesystem::path& path)
{
    return "\"" + path.string() + "\"";
}

#else

constexpr const char* default_compiler = "c++";
constexpr const char* empty_file = "/dev/null";
constexpr const char* compile_options =
    " -std=c++17 -O3 -march=native -fPIC -shared -fvisibility=hidden "
    "-fvisibility-inlines-hidden " CHRONO_COMPUTE_CPU_KERNEL_OPTIONS;

FILE* OpenPipe(const std::string& command)
{
    return popen(command.c_str(), "r");
}

int ClosePipe(FILE* pipe)
{
    return pclose(pipe);
}

std::string Quote(const std::filesystem::path& path)
{
    std::string quoted = "'";
    for (const char character : path.string())
    {
        if (character == '\'')
            quoted += "'\\'";
        quoted += character;
    }
    return quoted + "'";
}

#endif

struct CommandResult {
    bool has_succeeded;
    std::string output;
};

CommandResult RunCommand(const std::string& command)
{
    FILE* pipe = OpenPipe(command + " 2>&1");
    if (!pipe)
        return {false, "no process could be started"};

    constexpr size_t part_size = 4096;
    std::string output;
    std::array<char, part_size> part;
    while (const size_t size = std::fread(part.data(), 1, part.size(), pipe))
        output.append(part.data(), size);
    return {ClosePipe(pipe) == 0, output};
}

std::string ChooseCommand()
{
    for (const char* variable : {"CHRONO_COMPUTE_CXX", "CXX"})
    {
        const char* command = std::getenv(variable);
        if (command && *command != '\0')
            return command;
    }
    return default_compiler;
}

std::string ReadPredefinedMacros(const std::string& command)
{
    const CommandResult macros = RunCommand(command + " -march=native -dM -E -x c++ " + empty_file);
    if (!macros.has_succeeded)
        throw UnsupportedError(
            "Kernels compiled at run time need a C++ compiler on the CPU, {} doesn't run, set "
            "CHRONO_COMPUTE_CXX to GCC or Clang\n{}",
            command,
            macros.output
        );
    return macros.output;
}

void WriteBytes(const std::filesystem::path& path, std::string_view bytes)
{
    std::filesystem::create_directories(path.parent_path());
    std::ofstream file(path, std::ios::binary);
    file.write(bytes.data(), static_cast<std::streamsize>(bytes.size()));
    if (!file.flush())
        throw DriverError("Cannot write {}", path.u8string());
}

}  // namespace

CpuCompiler::CpuCompiler()
    : m_command(ChooseCommand()),
      m_description(m_command + compile_options + "\n" + ReadPredefinedMacros(m_command))
{
    for (const SourceFile& file : embedded_cpu_prelude)
        m_description.append(file.text);
}

const std::string& CpuCompiler::Describe() const
{
    return m_description;
}

std::string CpuCompiler::Compile(const std::string& name, const std::string& source) const
{
    const TemporaryFolder folder;
    for (const SourceFile& file : embedded_cpu_prelude)
        WriteBytes(folder.GetPath() / file.path, file.text);

    const std::filesystem::path source_file = folder.GetPath() / "kernels.cpp";
    const std::filesystem::path image_file = folder.GetPath() / "kernels.so";
    WriteBytes(source_file, source);

    const CommandResult result = RunCommand(
        m_command + compile_options + " -I" + Quote(folder.GetPath()) + " " + Quote(source_file) +
        " -o " + Quote(image_file)
    );
    const std::optional<std::string> image = ReadFile(image_file);
    if (!result.has_succeeded || !image)
        throw DriverError("{} could not compile {}\n{}", m_command, name, result.output);
    return *image;
}

}  // namespace chrono_compute

// SPDX-License-Identifier: BSD-3-Clause

#include <cstdlib>
#include <exception>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <iterator>
#include <memory>
#include <string>
#include <vector>

#include "chrono_compute/runtime/backends/cuda_hip/Hiprtc.h"
#include "chrono_compute/runtime/backends/cuda_hip/Nvrtc.h"
#include "chrono_compute/runtime/core/Error.h"

namespace cc = chrono_compute;

namespace {

std::unique_ptr<cc::DriverCompiler> CreateCompiler(const std::string& name)
{
    if (name == "nvrtc")
        return std::make_unique<cc::Nvrtc>();
    if (name == "hiprtc")
        return std::make_unique<cc::Hiprtc>();
    throw cc::ArgumentError("The compiler is nvrtc or hiprtc, not {}", name);
}

std::string ReadTextFile(const std::filesystem::path& path)
{
    std::ifstream file(path, std::ios::binary);
    if (!file)
        throw cc::ArgumentError("Could not open {}", path.u8string());
    return std::string(std::istreambuf_iterator<char>(file), {});
}

bool Compiles(
    const cc::DriverCompiler& compiler,
    const std::string& arch,
    const std::filesystem::path& path
)
{
    try
    {
        compiler.Compile({cc::CompleteSource(ReadTextFile(path)), arch});
        return true;
    }
    catch (const cc::DriverError& error)
    {
        std::cerr << path.u8string() << " failed for " << arch << "\n" << error.what() << "\n";
        return false;
    }
}

}  // namespace

int main(int argument_count, char** arguments)
{
    try
    {
        const std::vector<std::string> given(arguments + 1, arguments + argument_count);
        constexpr size_t first_source = 2;
        if (given.size() <= first_source)
            throw cc::ArgumentError(
                "Usage is chrono_compute_driver_check nvrtc|hiprtc ARCH FILE..."
            );

        const std::unique_ptr<cc::DriverCompiler> compiler = CreateCompiler(given[0]);
        const std::string& arch = given[1];
        size_t compiled = 0;
        for (size_t index = first_source; index < given.size(); ++index)
            compiled += Compiles(*compiler, arch, given[index]) ? 1 : 0;

        const size_t source_count = given.size() - first_source;
        std::cout << compiler->Describe({"", arch}) << " compiled " << compiled << " of "
                  << source_count << " files\n";
        return compiled == source_count ? EXIT_SUCCESS : EXIT_FAILURE;
    }
    catch (const std::exception& error)
    {
        std::cerr << error.what() << "\n";
        return EXIT_FAILURE;
    }
}

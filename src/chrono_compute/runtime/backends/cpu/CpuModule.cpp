// SPDX-License-Identifier: BSD-3-Clause

#include "chrono_compute/runtime/backends/cpu/CpuModule.h"

#include <fstream>
#include <optional>
#include <string>
#include <string_view>

#include "chrono_compute/runtime/backends/cpu/CpuCompiler.h"
#include "chrono_compute/runtime/backends/cpu/CpuSource.h"
#include "chrono_compute/runtime/core/ContentHash.h"
#include "chrono_compute/runtime/core/DiskCache.h"
#include "chrono_compute/runtime/core/Error.h"
#include "chrono_compute/runtime/core/KernelCache.h"
#include "chrono_compute/runtime/core/Logger.h"
#include "chrono_compute/runtime/core/Stopwatch.h"
#include "chrono_compute/runtime/core/TemporaryFolder.h"

namespace chrono_compute {

namespace {

std::string MakeSource(const KernelCode& code)
{
    const CpuRunners runners = {
        "#include \"chrono_compute/runtime/backends/cpu/prelude/CpuGroupLaunch.h\"\n\n"
        "namespace chrono_compute::runtime_kernels {\n\n"
        "extern \"C\" __attribute__((visibility(\"default\"))) " +
            DeclareCpuRunner(code.name) + ";\n\n}  // namespace chrono_compute::runtime_kernels\n",
        "chrono_compute::runtime_kernels"
    };
    const CpuEntryPoint entry_point = {
        code.name,
        code.block_shape,
        {code.parameter_offsets, code.parameter_offsets + code.parameter_count}
    };
    const std::string_view cuda_source(static_cast<const char*>(code.cuda_source), code.cuda_size);
    return MakeCpuSource(runners, {{"kernels", cuda_source, {entry_point}}});
}

std::unique_ptr<const Library> OpenImage(const std::string& image)
{
    const TemporaryFolder folder;
    const std::filesystem::path file = folder.GetPath() / "kernels.so";
    std::ofstream(file, std::ios::binary) << image;
    return std::make_unique<const Library>(file);
}

std::unique_ptr<const Library> OpenStoredImage(const DiskCache& images, const CacheEntry& entry)
{
    const std::optional<std::string> image = images.Load(entry, ".so");
    if (!image)
        return nullptr;

    try
    {
        std::unique_ptr<const Library> library = OpenImage(*image);
        images.MarkUsed(entry);
        return library;
    }
    catch (const DriverError& error)
    {
        LogDebug("The cached kernel {} doesn't load, {}", entry.name, error.what());
        return nullptr;
    }
}

std::unique_ptr<const Library> CompileOrLoadLibrary(const KernelCode& code)
{
    if (code.cuda_size == 0)
        throw UnsupportedError("{} has no CPU version", code.name);

    static const CpuCompiler compiler;
    const Stopwatch stopwatch;
    const std::string source = MakeSource(code);
    ContentHash hash;
    hash.Append(compiler.Describe());
    hash.Append(source);

    const DiskCache images(GetKernelCacheDirectory(), GetKernelCacheSizeLimit());
    const CacheEntry entry = {code.name, hash.GetValue()};
    std::unique_ptr<const Library> library = OpenStoredImage(images, entry);
    const bool is_cached = library != nullptr;
    if (!is_cached)
    {
        const std::string image = compiler.Compile(code.name, source);
        library = OpenImage(image);
        images.Store(entry, {{".so", image}});
    }

    LogDebug(
        "Kernel {} load on device 'cpu' took {} ({})",
        code.name,
        stopwatch.FormatElapsed(),
        is_cached ? "cached" : "compiled"
    );
    return library;
}

}  // namespace

CpuModule::CpuModule(const KernelCode& code)
    : m_library(code.run_cpu_groups ? nullptr : CompileOrLoadLibrary(code)),
      m_runner(
          m_library ? m_library->GetFunction<void(const CpuGroupLaunch&)>(
                          NameCpuRunner(code.name).c_str()
                      )
                    : code.run_cpu_groups
      )
{
}

CpuGroupRunner CpuModule::GetRunner() const
{
    return m_runner;
}

}  // namespace chrono_compute

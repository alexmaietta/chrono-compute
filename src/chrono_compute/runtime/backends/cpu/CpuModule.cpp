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

namespace chrono_compute {

namespace {

#if defined(_WIN32)
constexpr const char* export_attribute = "__attribute__((dllexport)) ";
#else
constexpr const char* export_attribute = "__attribute__((visibility(\"default\"))) ";
#endif

std::string MakeSource(const KernelCode& code)
{
    const CpuRunners runners = {
        "#include \"chrono_compute/runtime/backends/cpu/prelude/CpuGroupLaunch.h\"\n\n"
        "namespace chrono_compute::runtime_kernels {\n\n"
        "extern \"C\" " +
            std::string(export_attribute) + DeclareCpuRunner(code.name) +
            ";\n\n}  // namespace chrono_compute::runtime_kernels\n",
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

std::filesystem::path WriteImage(const std::filesystem::path& folder, const std::string& bytes)
{
    const std::filesystem::path file = folder / "kernels.so";
    std::ofstream(file, std::ios::binary) << bytes;
    return file;
}

std::unique_ptr<const CpuImage> OpenStoredImage(const DiskCache& images, const CacheEntry& entry)
{
    const std::optional<std::string> bytes = images.Load(entry, ".so");
    if (!bytes)
        return nullptr;

    try
    {
        auto image = std::make_unique<const CpuImage>(*bytes);
        images.MarkUsed(entry);
        return image;
    }
    catch (const DriverError& error)
    {
        LogDebug("The cached kernel {} doesn't load, {}", entry.name, error.what());
        return nullptr;
    }
}

std::unique_ptr<const CpuImage> CompileOrLoadImage(const KernelCode& code)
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
    std::unique_ptr<const CpuImage> image = OpenStoredImage(images, entry);
    const bool is_cached = image != nullptr;
    if (!is_cached)
    {
        const std::string bytes = compiler.Compile(code.name, source);
        image = std::make_unique<const CpuImage>(bytes);
        images.Store(entry, {{".so", bytes}});
    }

    LogDebug(
        "Kernel {} load on device 'cpu' took {} ({})",
        code.name,
        stopwatch.FormatElapsed(),
        is_cached ? "cached" : "compiled"
    );
    return image;
}

}  // namespace

CpuImage::CpuImage(const std::string& bytes)
    : m_library(WriteImage(m_folder.GetPath(), bytes))
{
}

const Library& CpuImage::GetLibrary() const
{
    return m_library;
}

CpuModule::CpuModule(const KernelCode& code)
    : m_image(code.run_cpu_groups ? nullptr : CompileOrLoadImage(code)),
      m_runner(
          m_image ? m_image->GetLibrary().GetFunction<void(const CpuGroupLaunch&)>(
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

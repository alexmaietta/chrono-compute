// SPDX-License-Identifier: BSD-3-Clause

#include "chrono_compute/runtime/backends/cuda_hip/DriverModule.h"

#include <optional>
#include <string>
#include <string_view>
#include <utility>

#include "chrono_compute/runtime/core/ContentHash.h"
#include "chrono_compute/runtime/core/DiskCache.h"
#include "chrono_compute/runtime/core/Error.h"
#include "chrono_compute/runtime/core/KernelCache.h"
#include "chrono_compute/runtime/core/Logger.h"
#include "chrono_compute/runtime/core/Stopwatch.h"

namespace chrono_compute {

namespace {

struct KernelGlobals {
    uint64_t kernel_hash;
    IndexFaultRange index_faults;
    uint32_t texture_paths;
};

CacheEntry DescribeImageEntry(
    const DriverContext& context,
    const char* name,
    const CompileRequest& request
)
{
    const std::string compiler = context.GetCompiler().Describe(request);

    ContentHash hash;
    hash.Append(compiler.data(), compiler.size());
    hash.Append(request.source.data(), request.source.size());
    return {name, hash.GetValue()};
}

void* CompileModule(
    const DriverContext& context,
    const CompileRequest& request,
    const DiskCache& images,
    const CacheEntry& entry,
    const std::string& extension
)
{
    const std::string image = context.GetCompiler().Compile(request);

    void* module = nullptr;
    context.Call(context.GetApi().load_module, &module, image.data());
    images.Store(entry, {{extension, image}});
    return module;
}

void* LoadModule(const DriverContext& context, const KernelCode& code)
{
    if (code.cuda_size == 0)
        throw UnsupportedError("{} has no code for {}", code.name, context.GetTarget().alias);

    const Stopwatch stopwatch;
    const std::string_view kernels(static_cast<const char*>(code.cuda_source), code.cuda_size);
    const CompileRequest request = {
        ComposeSource(kernels, code.name), context.GetTarget().arch, code.max_registers
    };

    const std::string extension = ".image";
    const DiskCache images(GetKernelCacheDirectory(), GetKernelCacheSizeLimit());
    const CacheEntry entry = DescribeImageEntry(context, code.name, request);
    const std::optional<std::string> stored = images.Load(entry, extension);

    void* module = nullptr;
    const bool is_cached =
        stored && context.Try(context.GetApi().load_module, &module, stored->data()) == 0;
    if (is_cached)
        images.MarkUsed(entry);
    else
        module = CompileModule(context, request, images, entry, extension);

    LogDebug(
        "Kernel {} load on device '{}' took {} ({})",
        code.name,
        context.GetTarget().alias,
        stopwatch.FormatElapsed(),
        is_cached ? "cached" : "compiled"
    );
    return module;
}

}  // namespace

DriverModule::DriverModule(std::shared_ptr<const DriverContext> context, const KernelCode& code)
    : m_context(std::move(context)),
      m_handle(LoadModule(*m_context, code))
{
}

DriverModule::~DriverModule()
{
    m_context->CallOrWarn(m_context->GetApi().unload_module, m_handle);
}

void* DriverModule::FindFunction(const char* name) const
{
    void* function = nullptr;
    m_context->Call(m_context->GetApi().get_function, &function, m_handle, name);
    return function;
}

void DriverModule::BindGlobals(const KernelCode& code, const IndexFaultRange& faults) const
{
    constexpr int not_found = 500;
    constexpr size_t size_without_textures = offsetof(KernelGlobals, texture_paths);
    const DriverApi& api = m_context->GetApi();
    uint64_t target = 0;
    size_t size = 0;
    const int result =
        m_context->Try(api.get_global, &target, &size, m_handle, "SLANG_globalParams");
    if (result == not_found)
        return;
    api.Check(result, api.get_global.name);

    const KernelGlobals globals = {code.hash, faults, code.texture_paths};
    if (size != size_without_textures && size != sizeof(globals))
        throw DriverError(
            "The kernel globals take {} bytes, not the {} or {} this backend fills",
            size,
            size_without_textures,
            sizeof(globals)
        );
    m_context->Write(target, &globals, size);
}

}  // namespace chrono_compute

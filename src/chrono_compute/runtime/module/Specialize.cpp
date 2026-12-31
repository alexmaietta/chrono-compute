// SPDX-License-Identifier: BSD-3-Clause

#include "chrono_compute/runtime/module/Specialize.h"

#include <exception>
#include <functional>
#include <future>
#include <map>
#include <memory>
#include <mutex>
#include <string_view>
#include <utility>

#include "chrono_compute/runtime/compiler/KernelReflection.h"
#include "chrono_compute/runtime/compiler/SlangCompiler.h"
#include "chrono_compute/runtime/core/ContentHash.h"
#include "chrono_compute/runtime/core/Error.h"
#include "chrono_compute/runtime/module/ModuleCache.h"

namespace chrono_compute {

namespace {

struct SpecializedKernel {
    CompiledModule module;
    KernelCode code;
};

uint64_t MakeCacheKey(const GenericKernelCode& code, const std::vector<std::string>& type_arguments)
{
    static const ContentHash start = StartCacheKey();
    ContentHash hash = start;
    hash.Append(&code.module.hash, sizeof(code.module.hash));
    hash.Append(code.name);
    hash.Append(&code.signature, sizeof(code.signature));
    for (const std::string& type_argument : type_arguments)
        hash.Append(type_argument);
    return hash.GetValue();
}

std::unique_ptr<const SpecializedKernel> CompileSpecialization(
    const SlangSpecialization& specialization,
    uint64_t key,
    uint64_t signature
)
{
    CompiledModule module = CompileOrLoadSpecialization(specialization, key);

    const CompiledKernel& kernel = module.kernels.at(0);
    if (HashSignature(kernel) != signature)
        throw ArgumentError(
            "Specializing {}.{} changes the parameters it was built with",
            specialization.module.name,
            specialization.kernel
        );

    auto specialized =
        std::make_unique<SpecializedKernel>(SpecializedKernel{std::move(module), {}});
    specialized->code =
        DescribeKernelCode(specialized->module, specialized->module.kernels.front());
    return specialized;
}

class SpecializationCache {
  public:
    using Compile = std::function<std::unique_ptr<const SpecializedKernel>()>;

    const KernelCode& FindOrCompile(uint64_t key, const Compile& compile)
    {
        std::promise<Specialized> promise;
        std::unique_lock<std::mutex> lock(m_mutex);
        const auto [known, is_new] = m_specialized.try_emplace(key);
        if (is_new)
            known->second = promise.get_future().share();
        const std::shared_future<Specialized> result = known->second;
        lock.unlock();

        if (is_new)
            Fulfill(key, promise, compile);
        return result.get()->code;
    }

  private:
    using Specialized = std::shared_ptr<const SpecializedKernel>;

    void Fulfill(uint64_t key, std::promise<Specialized>& promise, const Compile& compile)
    {
        try
        {
            promise.set_value(compile());
        }
        catch (...)
        {
            const std::lock_guard<std::mutex> lock(m_mutex);
            m_specialized.erase(key);
            promise.set_exception(std::current_exception());
        }
    }

    std::mutex m_mutex;
    std::map<uint64_t, std::shared_future<Specialized>> m_specialized;
};

SpecializationCache& AccessCacheThatOutlivesWorkers()
{
    static SpecializationCache& cache = *new SpecializationCache();
    return cache;
}

}  // namespace

const KernelCode& SpecializeKernel(
    const GenericKernelCode& code,
    const std::vector<std::string>& type_arguments
)
{
    const uint64_t key = MakeCacheKey(code, type_arguments);
    return AccessCacheThatOutlivesWorkers().FindOrCompile(key, [&] {
        const KernelModuleIr& module = code.module;
        const std::string_view ir(reinterpret_cast<const char*>(module.words), module.byte_count);
        const SlangSpecialization specialization = {{module.name, ir}, code.name, type_arguments};
        return CompileSpecialization(specialization, key, code.signature);
    });
}

}  // namespace chrono_compute

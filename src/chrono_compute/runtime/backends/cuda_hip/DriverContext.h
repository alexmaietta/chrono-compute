// SPDX-License-Identifier: BSD-3-Clause

#pragma once

#include <cstddef>
#include <cstdint>
#include <memory>
#include <mutex>
#include <string>
#include <unordered_map>

#include "chrono_compute/runtime/backends/cuda_hip/DriverApi.h"
#include "chrono_compute/runtime/backends/cuda_hip/DriverCompiler.h"
#include "chrono_compute/runtime/backends/cuda_hip/ScopedContext.h"
#include "chrono_compute/runtime/core/Library.h"

namespace chrono_compute {

struct DriverVendor {
    std::shared_ptr<const Library> library;
    DriverApi api;
    const DriverCompiler& (*get_compiler)();
};

struct DriverTarget {
    int ordinal;
    int device;
    std::string alias;
    std::string arch;
};

class DriverContext {
  public:
    DriverContext(std::shared_ptr<const DriverVendor> vendor, DriverTarget target);
    ~DriverContext();

    DriverContext(const DriverContext&) = delete;
    DriverContext& operator=(const DriverContext&) = delete;

    const DriverApi& GetApi() const;
    const DriverCompiler& GetCompiler() const;
    const DriverTarget& GetTarget() const;
    void* GetHandle() const;

    std::shared_ptr<void> CreateStream(int priority) const;
    std::shared_ptr<void> ShareStream(void* stream) const;

    uint64_t Allocate(size_t size) const;
    void Free(uint64_t address) const noexcept;
    void Write(uint64_t target, const void* data, size_t size) const;

    template <typename... Parameters, typename... Arguments>
    void Call(const DriverFunction<Parameters...>& function, Arguments... arguments) const
    {
        GetApi().Check(Try(function, arguments...), function.name);
    }

    template <typename... Parameters, typename... Arguments>
    void CallOrWarn(
        const DriverFunction<Parameters...>& function,
        Arguments... arguments
    ) const noexcept
    {
        GetApi().Warn(Try(function, arguments...), function.name, m_target.alias);
    }

    template <typename... Parameters, typename... Arguments>
    [[nodiscard]] int Try(
        const DriverFunction<Parameters...>& function,
        Arguments... arguments
    ) const
    {
        const ScopedContext scope(GetApi(), m_handle, m_target.alias);
        const int code = scope.GetErrorCode();
        return code == 0 ? function.call(arguments...) : code;
    }

  private:
    void* RetainHandle() const;
    void* SetUpMemoryPool() const;
    void ApplyReportedCacheFetchSize() const;
    void DestroyStream(void* stream) const noexcept;

    std::shared_ptr<const DriverVendor> m_vendor;
    DriverTarget m_target;
    void* m_handle;
    void* m_memory_pool;
    mutable std::mutex m_streams_mutex;
    mutable std::unordered_map<void*, std::weak_ptr<void>> m_streams;
    std::shared_ptr<void> m_transfers;
};

}  // namespace chrono_compute

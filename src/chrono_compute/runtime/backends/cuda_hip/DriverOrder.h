// SPDX-License-Identifier: BSD-3-Clause

#pragma once

#include <cstdint>
#include <map>
#include <memory>
#include <mutex>
#include <optional>
#include <thread>
#include <utility>
#include <vector>

#include "chrono_compute/runtime/backends/IDevice.h"
#include "chrono_compute/runtime/backends/IFence.h"
#include "chrono_compute/runtime/backends/cuda_hip/DriverContext.h"
#include "chrono_compute/runtime/backends/cuda_hip/DriverCounter.h"
#include "chrono_compute/runtime/core/SharedHandle.h"

namespace chrono_compute {

class DriverImportedFence {
  public:
    DriverImportedFence(std::shared_ptr<const DriverContext> context, SharedHandle handle);
    ~DriverImportedFence();

    DriverImportedFence(const DriverImportedFence&) = delete;
    DriverImportedFence& operator=(const DriverImportedFence&) = delete;

    void MakeWait(void* stream, uint64_t value) const;
    void Signal(void* stream, uint64_t value) const;

  private:
    std::shared_ptr<const DriverContext> m_context;
    void* m_semaphore = nullptr;
};

class IDriverOrder {
  public:
    virtual ~IDriverOrder() = default;

    virtual void MakeWait(void* stream, const FenceMark& mark) = 0;
    virtual std::optional<FenceMark> Signal(void* stream) = 0;
};

using DriverCaller = std::pair<void*, std::thread::id>;

class NativeDriverOrder : public IDriverOrder {
  public:
    explicit NativeDriverOrder(std::shared_ptr<const DriverContext> context);

    void MakeWait(void* stream, const FenceMark& mark) override;
    std::optional<FenceMark> Signal(void* stream) override;

  private:
    std::shared_ptr<const DriverContext> m_context;
};

class ImportedDriverOrder : public IDriverOrder {
  public:
    ImportedDriverOrder(std::shared_ptr<const DriverContext> context, IDevice& device);

    void MakeWait(void* stream, const FenceMark& mark) override;
    std::optional<FenceMark> Signal(void* stream) override;

  private:
    struct ImportedFence {
        std::weak_ptr<const IFence> fence;
        std::shared_ptr<const DriverImportedFence> imported;
    };

    struct SignaledFence {
        std::shared_ptr<const IFence> fence;
        std::shared_ptr<const DriverImportedFence> imported;
        uint64_t value = 0;
    };

    std::shared_ptr<const DriverImportedFence> Import(const std::shared_ptr<const IFence>& fence);

    std::shared_ptr<const DriverContext> m_context;
    IDevice& m_device;
    std::mutex m_mutex;
    std::vector<ImportedFence> m_imports;
    std::map<DriverCaller, SignaledFence> m_signals;
};

class CountedDriverOrder : public IDriverOrder {
  public:
    CountedDriverOrder(std::shared_ptr<const DriverContext> context, IDevice& device);
    ~CountedDriverOrder() override;

    CountedDriverOrder(const CountedDriverOrder&) = delete;
    CountedDriverOrder& operator=(const CountedDriverOrder&) = delete;

    void MakeWait(void* stream, const FenceMark& mark) override;
    std::optional<FenceMark> Signal(void* stream) override;

  private:
    struct FollowedFence {
        std::weak_ptr<const IFence> fence;
        std::unique_ptr<DriverCounter> counter;
    };

    struct SignaledFence {
        std::shared_ptr<IFence> fence;
        uint64_t value = 0;
    };

    DriverCounter& FindCounter(const std::shared_ptr<const IFence>& fence);

    std::shared_ptr<const DriverContext> m_context;
    IDevice& m_device;
    std::mutex m_mutex;
    std::vector<FollowedFence> m_counters;
    std::map<DriverCaller, SignaledFence> m_signals;
};

std::unique_ptr<IDriverOrder> CreateDriverOrder(
    const std::shared_ptr<const DriverContext>& context,
    IDevice& device
);

}  // namespace chrono_compute

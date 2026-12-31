// SPDX-License-Identifier: BSD-3-Clause

#pragma once

#include <cstdint>
#include <functional>
#include <future>
#include <memory>
#include <string>
#include <variant>
#include <vector>

#include "chrono_compute/runtime/backends/IKernel.h"
#include "chrono_compute/runtime/backends/KernelCode.h"

namespace chrono_compute {

struct DeviceState;

struct HeldKernelCode {
    HeldKernelCode(const KernelCode& kernel_code, std::shared_ptr<const void> code_owner = nullptr);

    KernelCode code;
    std::shared_ptr<const void> owner;
};

struct DeferredKernelCode {
    std::string name;
    std::function<HeldKernelCode()> generate;
};

using KernelRequest = std::variant<HeldKernelCode, DeferredKernelCode>;

enum class KernelStage { Generating, Compiling };

struct LoadingKernel {
    std::string name;
    KernelStage stage;
    double elapsed_seconds;
};

struct KernelProgress {
    std::vector<LoadingKernel> loading;
    int32_t queued_count;
    int32_t loaded_count;
};

using LoadedKernel = std::shared_future<const IKernel*>;

class KernelLoad {
  public:
    KernelLoad(std::shared_ptr<DeviceState> device, std::vector<LoadedKernel> kernels);

    int32_t GetRemainingCount() const;
    bool IsComplete() const;
    void Synchronize() const;

  private:
    std::shared_ptr<DeviceState> m_device;
    std::vector<LoadedKernel> m_kernels;
};

}  // namespace chrono_compute

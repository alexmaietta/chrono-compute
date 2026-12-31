// SPDX-License-Identifier: BSD-3-Clause

#pragma once

#include <cstdint>
#include <memory>
#include <mutex>
#include <string>
#include <unordered_map>
#include <vector>

#include "chrono_compute/runtime/backends/IDevice.h"
#include "chrono_compute/runtime/device/InternalMemory.h"
#include "chrono_compute/runtime/device/StreamState.h"

namespace chrono_compute {

class KernelReports {
  public:
    KernelReports(IDevice& device, InternalMemory& memory);

    void RegisterKernel(const KernelCode& code);
    void AddSubmission(const FenceMark& submission);
    void Deliver();

  private:
    void DeliverPrints();
    void ThrowPendingFault();
    void ThrowPendingOverflow();
    void ThrowPendingAppendOverflow();
    bool IsDeviceIdle() const;
    std::vector<uint32_t> TakePrintedWords();

    std::shared_ptr<IBuffer> m_buffer;
    std::unordered_map<uint64_t, std::string> m_kernel_names;
    std::unordered_map<uint32_t, std::string> m_printf_formats;
    std::vector<FenceMark> m_submissions;
    std::mutex m_mutex;
};

}  // namespace chrono_compute

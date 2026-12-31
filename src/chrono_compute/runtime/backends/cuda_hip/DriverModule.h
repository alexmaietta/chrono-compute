// SPDX-License-Identifier: BSD-3-Clause

#pragma once

#include <cstddef>
#include <cstdint>
#include <memory>

#include "chrono_compute/runtime/backends/KernelCode.h"
#include "chrono_compute/runtime/backends/cuda_hip/DriverContext.h"

namespace chrono_compute {

struct IndexFaultRange {
    uint64_t address;
    size_t block_count;
};

class DriverModule {
  public:
    DriverModule(std::shared_ptr<const DriverContext> context, const KernelCode& code);
    ~DriverModule();

    DriverModule(const DriverModule&) = delete;
    DriverModule& operator=(const DriverModule&) = delete;

    void* FindFunction(const char* name) const;
    void BindGlobals(const KernelCode& code, const IndexFaultRange& faults) const;

  private:
    std::shared_ptr<const DriverContext> m_context;
    void* m_handle;
};

}  // namespace chrono_compute

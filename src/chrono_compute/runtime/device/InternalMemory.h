// SPDX-License-Identifier: BSD-3-Clause

#pragma once

#include <cstddef>
#include <memory>
#include <string>

#include "chrono_compute/runtime/backends/IDevice.h"
#include "chrono_compute/runtime/device/MemoryLedger.h"

namespace chrono_compute {

class InternalMemory {
  public:
    explicit InternalMemory(IDevice& device);

    std::shared_ptr<IBuffer> CreateBuffer(const std::string& label, const BufferDesc& desc);
    MemoryReport Report() const;

  private:
    IDevice& m_device;
    std::shared_ptr<MemoryLedger> m_ledger;
};

}  // namespace chrono_compute

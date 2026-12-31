// SPDX-License-Identifier: BSD-3-Clause

#pragma once

#include <memory>

#include "chrono_compute/runtime/backends/IBuffer.h"

namespace chrono_compute {

class CpuBuffer : public IBuffer {
  public:
    explicit CpuBuffer(size_t size);
    CpuBuffer(std::shared_ptr<std::byte> memory, size_t size);

    size_t GetSize() const override;
    uint64_t GetDeviceAddress() const override;

    SharedMemory ShareMemory() const override;

    void Write(size_t offset, const void* data, size_t size) override;
    void Read(size_t offset, void* data, size_t size) const override;

  private:
    std::shared_ptr<std::byte> m_memory;
    size_t m_size;
};

}  // namespace chrono_compute

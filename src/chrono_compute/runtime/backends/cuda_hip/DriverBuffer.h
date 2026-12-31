// SPDX-License-Identifier: BSD-3-Clause

#pragma once

#include <memory>

#include "chrono_compute/runtime/backends/IBuffer.h"
#include "chrono_compute/runtime/backends/cuda_hip/DriverContext.h"

namespace chrono_compute {

class DriverBuffer : public IBuffer {
  public:
    DriverBuffer(std::shared_ptr<const DriverContext> context, const BufferDesc& desc);
    ~DriverBuffer() override;

    DriverBuffer(const DriverBuffer&) = delete;
    DriverBuffer& operator=(const DriverBuffer&) = delete;

    size_t GetSize() const override;
    uint64_t GetDeviceAddress() const override;

    SharedMemory ShareMemory() const override;

    void Write(size_t offset, const void* data, size_t size) override;
    void Read(size_t offset, void* data, size_t size) const override;

  private:
    std::byte* GetMappedRange(size_t offset, size_t size) const;

    std::shared_ptr<const DriverContext> m_context;
    size_t m_size;
    uint64_t m_address = 0;
    std::byte* m_mapped = nullptr;
};

}  // namespace chrono_compute

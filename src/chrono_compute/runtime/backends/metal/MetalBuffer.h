// SPDX-License-Identifier: BSD-3-Clause

#pragma once

#include <memory>

#include "chrono_compute/runtime/backends/IBuffer.h"
#include "chrono_compute/runtime/backends/metal/MetalContext.h"

namespace chrono_compute {

class MetalBuffer : public IBuffer {
  public:
    MetalBuffer(std::shared_ptr<const MetalContext> context, const BufferDesc& desc);
    ~MetalBuffer() override;

    MetalBuffer(const MetalBuffer&) = delete;
    MetalBuffer& operator=(const MetalBuffer&) = delete;

    size_t GetSize() const override;
    uint64_t GetDeviceAddress() const override;
    SharedMemory ShareMemory() const override;
    void Write(size_t offset, const void* data, size_t size) override;
    void Read(size_t offset, void* data, size_t size) const override;

    const MTL::Buffer& GetHandle() const;

  private:
    std::byte* GetMappedRange(size_t offset, size_t size) const;

    std::shared_ptr<const MetalContext> m_context;
    BufferDesc m_desc;
    NS::SharedPtr<MTL::Buffer> m_handle;
};

}  // namespace chrono_compute

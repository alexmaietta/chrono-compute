// SPDX-License-Identifier: BSD-3-Clause

#pragma once

#include <cstddef>
#include <cstdint>
#include <memory>

#include "chrono_compute/runtime/backends/IBuffer.h"
#include "chrono_compute/runtime/core/Attachments.h"
#include "chrono_compute/runtime/device/Device.h"
#include "chrono_compute/runtime/device/Readback.h"
#include "chrono_compute/runtime/device/Stream.h"

namespace chrono_compute {

struct BufferState {
    BufferState(const Device& buffer_device, std::shared_ptr<IBuffer> buffer);
    ~BufferState();

    BufferState(const BufferState&) = delete;
    BufferState& operator=(const BufferState&) = delete;

    Device device;
    std::shared_ptr<IBuffer> backend;
    Attachments attachments;
};

class Buffer {
  public:
    Buffer(const Device& device, size_t size);
    Buffer(const Device& device, std::unique_ptr<IBuffer> buffer);
    explicit Buffer(std::shared_ptr<BufferState> state);

    const Device& GetDevice() const;
    size_t GetSize() const;
    uint64_t GetAddress() const;
    IBuffer& GetBackend() const;
    const std::shared_ptr<BufferState>& GetState() const;

    void Write(size_t offset, const void* data, size_t size, const Stream& stream) const;
    void Read(size_t offset, void* data, size_t size, const Stream& stream) const;
    Readback ReadAsync(size_t offset, size_t size, const Stream& stream) const;
    void Fill(
        size_t offset,
        size_t size,
        const void* value,
        size_t value_size,
        const Stream& stream
    ) const;
    void CopyFrom(
        const Buffer& source,
        size_t source_offset,
        size_t offset,
        size_t size,
        const Stream& stream
    ) const;

  private:
    void CopyAcrossDevices(
        const Buffer& source,
        size_t source_offset,
        size_t offset,
        size_t size,
        const Stream& stream
    ) const;
    void CopyThroughHost(
        const Buffer& source,
        size_t source_offset,
        size_t offset,
        size_t size,
        const Stream& stream
    ) const;

    std::shared_ptr<BufferState> m_state;
};

}  // namespace chrono_compute

// SPDX-License-Identifier: BSD-3-Clause

#pragma once

#include <cstddef>
#include <cstdint>
#include <memory>
#include <optional>

#include "chrono_compute/runtime/device/Buffer.h"
#include "chrono_compute/runtime/device/Device.h"
#include "chrono_compute/runtime/device/Stream.h"

namespace chrono_compute {

class DriverMappedMemory;

namespace cuda {

std::optional<int> FindOrdinal(const Device& device);
std::optional<BackendKind> FindDriver(const Device& device);
Device FindDevice(int ordinal, BackendKind kind = BackendKind::Cuda);

uint64_t GetStreamHandle(const Stream& stream);
Stream WrapStream(const Device& device, uint64_t handle);
void WaitForDevice(uint64_t stream_handle, const Device& device);
void WaitForStream(const Stream& stream, uint64_t stream_handle);

Buffer WrapBuffer(
    const Device& device,
    uint64_t ptr,
    size_t size,
    std::shared_ptr<const void> owner
);

class MappedBuffer {
  public:
    explicit MappedBuffer(const Buffer& buffer);

    const Buffer& GetBuffer() const;
    int GetOrdinal() const;
    uint64_t GetPtr() const;

    void CopyFrom(uint64_t source, size_t size, uint64_t stream_handle) const;

  private:
    Buffer m_buffer;
    std::shared_ptr<const DriverMappedMemory> m_memory;
};

struct ImportedMemory {
    Buffer buffer;
    size_t offset;
    bool is_shared;
};

uint64_t GetImportStreamHandle(const Stream& stream);
ImportedMemory ImportMemory(
    const Stream& stream,
    uint64_t ptr,
    size_t size,
    std::shared_ptr<const void> owner
);

}  // namespace cuda

}  // namespace chrono_compute

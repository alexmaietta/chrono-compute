// SPDX-License-Identifier: BSD-3-Clause
#pragma once

#include <cstddef>
#include <cstdint>
#include <memory>
#include <string>
#include <string_view>

#include "chrono_compute/device/interop.h"
#include "chrono_compute/device/ref.h"
#include "chrono_compute/device_export.h"
#include "chrono_compute/util/span.h"

namespace chrono_compute::device {

class Device;
class BufferRange;
struct Allocation;

enum class MemoryType : uint32_t { Device, Upload, Readback, Shared };

struct BufferDesc {
    uint64_t bytes = 0;
    MemoryType memory = MemoryType::Device;
    std::string label;
    bool exportable = false;
};

struct MemoryStats {
    uint64_t allocatedBytes = 0;
    uint64_t peakBytes = 0;
    uint64_t allocations = 0;
    uint64_t reservedBytes = 0;
};

class CHRONO_COMPUTE_DEVICE_API Buffer : public RefCounted {
  public:
    ~Buffer() override;

    Device& GetDevice() const;
    uint64_t Bytes() const;
    MemoryType Memory() const;
    std::string_view Label() const;
    uint64_t Address() const;
    util::Span<std::byte> HostView() const;

    BufferRange Slice(uint64_t offset, uint64_t bytes);
    BufferRange All();

    ExportedMemory Export() const;

  private:
    friend class BufferAccess;

    Buffer(Ref<Device> device, BufferDesc desc, std::shared_ptr<const Allocation> storage,
           uint64_t storageOffset);

    Ref<Device> m_device;
    BufferDesc m_desc;
    std::shared_ptr<const Allocation> m_storage;
    uint64_t m_storageOffset;
};

class CHRONO_COMPUTE_DEVICE_API BufferRange {
  public:
    BufferRange(Ref<Buffer> buffer, uint64_t offset, uint64_t bytes);

    Buffer& GetBuffer() const;
    uint64_t Offset() const;
    uint64_t Bytes() const;
    uint64_t Address() const;
    util::Span<std::byte> HostView() const;

    BufferRange Slice(uint64_t offset, uint64_t bytes) const;
    bool Precedes(const BufferRange& next) const;
    BufferRange Join(const BufferRange& next) const;

  private:
    Ref<Buffer> m_buffer;
    uint64_t m_offset;
    uint64_t m_bytes;
};

} // namespace chrono_compute::device

// SPDX-License-Identifier: BSD-3-Clause

#pragma once

#include <cstddef>
#include <cstdint>
#include <memory>
#include <utility>

#include "chrono_compute/runtime/core/Attachments.h"
#include "chrono_compute/runtime/core/Error.h"
#include "chrono_compute/runtime/core/SharedHandle.h"

namespace chrono_compute {

enum class MemoryType { DeviceLocal, Upload, ReadBack };

struct BufferDesc {
    size_t size;
    MemoryType memory_type;
};

struct SharedBlock {
    SharedBlock(SharedHandle block_handle, size_t block_size, bool has_dedicated_memory)
        : handle(std::move(block_handle)),
          size(block_size),
          is_dedicated(has_dedicated_memory)
    {
    }

    SharedHandle handle;
    size_t size;
    bool is_dedicated;
    Attachments attachments;
};

struct SharedMemory {
    std::shared_ptr<SharedBlock> block;
    size_t offset;
};

class IBuffer {
  public:
    virtual ~IBuffer() = default;

    virtual size_t GetSize() const = 0;
    virtual uint64_t GetDeviceAddress() const = 0;

    virtual SharedMemory ShareMemory() const = 0;

    virtual void Write(size_t offset, const void* data, size_t size) = 0;
    virtual void Read(size_t offset, void* data, size_t size) const = 0;
};

inline void RequireRange(const IBuffer& buffer, size_t offset, size_t size)
{
    const bool fits_in_buffer = offset <= buffer.GetSize() && size <= buffer.GetSize() - offset;
    if (!fits_in_buffer)
        throw ArgumentError(
            "Copying {} bytes at offset {} overruns a buffer of {}", size, offset, buffer.GetSize()
        );
}

}  // namespace chrono_compute

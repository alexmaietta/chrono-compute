// SPDX-License-Identifier: BSD-3-Clause
#include "chrono_compute/device/execution/transient_arena.h"

#include "chrono_compute/device/device.h"
#include "chrono_compute/device/memory/alignment.h"
#include "chrono_compute/device/memory/buffer_access.h"
#include "chrono_compute/device/memory/pool.h"

namespace chrono_compute::device {
namespace {

constexpr uint64_t kChunkBytes = kPooledBytesLimit;
constexpr size_t kReservedChunks = 2;

} // namespace

TransientArena::TransientArena(Device& device, Allocator& allocator)
    : m_device(device), m_allocator(allocator) {}

BufferRange TransientArena::Take(uint64_t bytes, MemoryType memory) {
    const BufferDesc desc{bytes, memory, "transient"};
    if (bytes > kChunkBytes) {
        return BufferAccess::Create(
                   Ref<Device>(&m_device), desc,
                   m_allocator.Allocate(RoundUp(bytes, kAllocationAlignment), memory), 0)
            ->All();
    }

    std::vector<Chunk>& chunks = m_chunks[size_t(memory)];
    Recycle(chunks);
    for (Chunk& chunk : chunks) {
        const uint64_t offset = RoundUp(chunk.used, kAllocationAlignment);
        if (offset + bytes <= chunk.allocation->bytes) {
            chunk.used = offset + bytes;
            return BufferAccess::Create(Ref<Device>(&m_device), desc, chunk.allocation, offset)
                ->All();
        }
    }

    chunks.push_back({m_allocator.Allocate(kChunkBytes, memory), bytes});
    return BufferAccess::Create(Ref<Device>(&m_device), desc, chunks.back().allocation, 0)->All();
}

void TransientArena::Recycle(std::vector<Chunk>& chunks) {
    size_t released = 0;
    for (size_t index = 0; index < chunks.size();) {
        if (!IsSoleOwner(chunks[index].allocation)) {
            ++index;
            continue;
        }
        if (++released > kReservedChunks) {
            chunks.erase(chunks.begin() + ptrdiff_t(index));
            continue;
        }
        chunks[index++].used = 0;
    }
}

} // namespace chrono_compute::device

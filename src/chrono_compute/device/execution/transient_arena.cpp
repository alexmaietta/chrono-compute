// SPDX-License-Identifier: BSD-3-Clause
#include "chrono_compute/device/execution/transient_arena.h"

#include <atomic>

#include "chrono_compute/device/device.h"
#include "chrono_compute/device/memory/alignment.h"
#include "chrono_compute/device/memory/block_pool.h"

namespace chrono_compute::device {
namespace {

constexpr uint64_t kChunkBytes = kPooledBytesLimit;
constexpr size_t kReservedChunks = 2;

bool IsReleased(const std::shared_ptr<const Allocation>& allocation) {
    const bool released = allocation.use_count() == 1;
    std::atomic_thread_fence(std::memory_order_acquire);
    return released;
}

} // namespace

TransientArena::TransientArena(Device& device, Allocator& allocator)
    : m_device(device), m_allocator(allocator) {}

BufferRange TransientArena::Take(uint64_t bytes, MemoryType memory) {
    const BufferDesc desc{bytes, memory, "transient"};
    if (bytes > kChunkBytes) {
        return MakeRef<Buffer>(Ref<Device>(&m_device), desc,
                               m_allocator.Allocate(RoundUp(bytes, kAllocationAlignment), memory),
                               0)
            ->All();
    }

    std::vector<Chunk>& chunks = m_chunks[size_t(memory)];
    Recycle(chunks);
    for (Chunk& chunk : chunks) {
        const uint64_t offset = RoundUp(chunk.used, kAllocationAlignment);
        if (offset + bytes <= chunk.allocation->bytes) {
            chunk.used = offset + bytes;
            return MakeRef<Buffer>(Ref<Device>(&m_device), desc, chunk.allocation, offset)->All();
        }
    }

    chunks.push_back({m_allocator.Allocate(kChunkBytes, memory), bytes});
    return MakeRef<Buffer>(Ref<Device>(&m_device), desc, chunks.back().allocation, 0)->All();
}

void TransientArena::Recycle(std::vector<Chunk>& chunks) {
    size_t released = 0;
    for (size_t index = 0; index < chunks.size();) {
        if (!IsReleased(chunks[index].allocation)) {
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

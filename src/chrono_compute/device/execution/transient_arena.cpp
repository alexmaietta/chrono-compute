// SPDX-License-Identifier: BSD-3-Clause
#include "chrono_compute/device/execution/transient_arena.h"

#include <atomic>

#include "chrono_compute/device/device.h"

namespace chrono_compute::device {
namespace {

constexpr uint64_t kChunkBytes = uint64_t(1) << 20;
constexpr uint64_t kAlignment = 256;

uint64_t AlignUp(uint64_t bytes) {
    return (bytes + kAlignment - 1) / kAlignment * kAlignment;
}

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
                               m_allocator.Allocate(AlignUp(bytes), memory), 0)
            ->All();
    }

    for (Chunk& chunk : m_chunks) {
        if (chunk.memory != memory) {
            continue;
        }
        if (IsReleased(chunk.allocation)) {
            chunk.used = 0;
        }

        const uint64_t offset = AlignUp(chunk.used);
        if (offset + bytes <= chunk.allocation->bytes) {
            chunk.used = offset + bytes;
            return MakeRef<Buffer>(Ref<Device>(&m_device), desc, chunk.allocation, offset)->All();
        }
    }

    m_chunks.push_back({m_allocator.Allocate(kChunkBytes, memory), memory, bytes});
    return MakeRef<Buffer>(Ref<Device>(&m_device), desc, m_chunks.back().allocation, 0)->All();
}

} // namespace chrono_compute::device

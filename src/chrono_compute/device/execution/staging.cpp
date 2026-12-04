// SPDX-License-Identifier: BSD-3-Clause
#include "chrono_compute/device/execution/staging.h"

#include <utility>

#include "chrono_compute/device/device.h"

namespace chrono_compute::device {
namespace {

constexpr uint64_t kChunkBytes = uint64_t(1) << 20;
constexpr uint64_t kAlignment = 256;

uint64_t AlignUp(uint64_t bytes) {
    return (bytes + kAlignment - 1) / kAlignment * kAlignment;
}

} // namespace

StagingRing::StagingRing(Device& device, Allocator& allocator, MemoryType memory, std::string label)
    : m_device(device), m_allocator(allocator), m_memory(memory), m_label(std::move(label)) {}

BufferRange StagingRing::Take(uint64_t bytes, const QueueProgress& progress) {
    const BufferDesc desc{bytes, m_memory, m_label};
    if (bytes > kChunkBytes) {
        return MakeRef<Buffer>(Ref<Device>(&m_device), desc,
                               m_allocator.Allocate(AlignUp(bytes), m_memory), 0)
            ->All();
    }

    for (Chunk& chunk : m_chunks) {
        const bool idle = chunk.allocation.use_count() == 1 && chunk.lastUse <= progress.completed;
        if (idle) {
            chunk.used = 0;
        }

        const uint64_t offset = AlignUp(chunk.used);
        if (offset + bytes <= chunk.allocation->bytes) {
            chunk.used = offset + bytes;
            chunk.lastUse = progress.pending;
            return MakeRef<Buffer>(Ref<Device>(&m_device), desc, chunk.allocation, offset)->All();
        }
    }

    m_chunks.push_back({m_allocator.Allocate(kChunkBytes, m_memory), bytes, progress.pending});
    return MakeRef<Buffer>(Ref<Device>(&m_device), desc, m_chunks.back().allocation, 0)->All();
}

} // namespace chrono_compute::device

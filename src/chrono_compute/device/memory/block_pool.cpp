// SPDX-License-Identifier: BSD-3-Clause
#include "chrono_compute/device/memory/block_pool.h"

#include <algorithm>
#include <array>
#include <iterator>
#include <map>
#include <mutex>
#include <optional>
#include <set>
#include <utility>
#include <vector>

#include "chrono_compute/device/backends/backend.h"
#include "chrono_compute/device/memory/alignment.h"

namespace chrono_compute::device {
namespace {

constexpr uint64_t kBlockBytes = uint64_t(64) << 20;
constexpr uint32_t kBlockUnits = uint32_t(kBlockBytes / kAllocationAlignment);
constexpr size_t kMemoryTypes = size_t(MemoryType::Shared) + 1;

struct TakenRange {
    uint32_t offset = 0;
    bool fresh = false;
};

} // namespace

class PoolBlock {
  public:
    PoolBlock(std::shared_ptr<const Allocation> memory, MemoryType type)
        : m_memory(std::move(memory)), m_type(type) {}

    std::optional<TakenRange> Take(uint32_t units) {
        const auto fitting = m_bySize.lower_bound({units, 0});
        if (fitting != m_bySize.end()) {
            const auto [available, offset] = *fitting;
            Remove(offset, available);
            if (available > units) {
                Insert(offset + units, available - units);
            }
            m_taken += units;
            return TakenRange{offset, false};
        }

        if (kBlockUnits - m_untouched < units) {
            return std::nullopt;
        }
        return TakeUntouched(units);
    }

    TakenRange TakeUntouched(uint32_t units) {
        const uint32_t offset = m_untouched;
        m_untouched += units;
        m_taken += units;
        return TakenRange{offset, true};
    }

    void Give(uint32_t offset, uint32_t units) {
        m_taken -= units;
        uint32_t start = offset;
        uint32_t end = offset + units;

        const auto after = m_byOffset.find(end);
        if (after != m_byOffset.end()) {
            const uint32_t afterUnits = after->second;
            Remove(end, afterUnits);
            end += afterUnits;
        }

        const auto following = m_byOffset.lower_bound(start);
        if (following != m_byOffset.begin()) {
            const auto [beforeOffset, beforeUnits] = *std::prev(following);
            if (beforeOffset + beforeUnits == start) {
                Remove(beforeOffset, beforeUnits);
                start = beforeOffset;
            }
        }

        Insert(start, end - start);
    }

    bool Unused() const {
        return m_taken == 0;
    }

    const Allocation& Memory() const {
        return *m_memory;
    }

    MemoryType Type() const {
        return m_type;
    }

  private:
    void Insert(uint32_t offset, uint32_t units) {
        m_byOffset.emplace(offset, units);
        m_bySize.emplace(units, offset);
    }

    void Remove(uint32_t offset, uint32_t units) {
        m_byOffset.erase(offset);
        m_bySize.erase({units, offset});
    }

    std::shared_ptr<const Allocation> m_memory;
    MemoryType m_type;
    uint32_t m_untouched = 0;
    uint32_t m_taken = 0;
    std::map<uint32_t, uint32_t> m_byOffset;
    std::set<std::pair<uint32_t, uint32_t>> m_bySize;
};

struct PooledBlocks {
    void Return(PoolBlock& block, uint32_t offset, uint32_t units) {
        std::unique_ptr<PoolBlock> freedAfterUnlock;
        const std::lock_guard<std::mutex> lock(mutex);
        block.Give(offset, units);
        if (block.Unused()) {
            freedAfterUnlock = DetachSpare(block);
        }
    }

    std::unique_ptr<PoolBlock> DetachSpare(const PoolBlock& block) {
        std::vector<std::unique_ptr<PoolBlock>>& typed = blocks[size_t(block.Type())];
        const auto unused = std::count_if(typed.begin(), typed.end(),
                                          [](const auto& held) { return held->Unused(); });
        if (unused < 2) {
            return nullptr;
        }

        const auto found = std::find_if(typed.begin(), typed.end(),
                                        [&](const auto& held) { return held.get() == &block; });
        std::unique_ptr<PoolBlock> spare = std::move(*found);
        typed.erase(found);
        return spare;
    }

    std::mutex mutex;
    std::array<std::vector<std::unique_ptr<PoolBlock>>, kMemoryTypes> blocks;
};

namespace {

class PooledAllocation final : public Allocation {
  public:
    PooledAllocation(std::shared_ptr<PooledBlocks> pool, PoolBlock& block, TakenRange taken,
                     uint32_t units)
        : m_pool(std::move(pool)), m_block(block), m_offset(taken.offset), m_units(units) {
        const uint64_t start = uint64_t(taken.offset) * kAllocationAlignment;
        const Allocation& memory = block.Memory();
        address = memory.address + start;
        bytes = uint64_t(units) * kAllocationAlignment;
        if (!memory.host.empty()) {
            host = memory.host.subspan(size_t(start), size_t(bytes));
        }
        zeroed = taken.fresh && memory.zeroed;
    }

    ~PooledAllocation() override {
        m_pool->Return(m_block, m_offset, m_units);
    }

    Location Root() const override {
        return {m_block.Memory(), uint64_t(m_offset) * kAllocationAlignment};
    }

  private:
    std::shared_ptr<PooledBlocks> m_pool;
    PoolBlock& m_block;
    uint32_t m_offset;
    uint32_t m_units;
};

} // namespace

BlockPool::BlockPool(backends::BackendDevice& backend)
    : m_backend(backend), m_blocks(std::make_shared<PooledBlocks>()) {}

std::shared_ptr<const Allocation> BlockPool::Allocate(uint64_t bytes, MemoryType memory) {
    const uint32_t units =
        uint32_t(std::max<uint64_t>(DivideRoundingUp(bytes, kAllocationAlignment), 1));
    {
        const std::lock_guard<std::mutex> lock(m_blocks->mutex);
        for (const std::unique_ptr<PoolBlock>& block : m_blocks->blocks[size_t(memory)]) {
            if (const std::optional<TakenRange> taken = block->Take(units)) {
                return std::make_shared<PooledAllocation>(m_blocks, *block, *taken, units);
            }
        }
    }

    auto added = std::make_unique<PoolBlock>(m_backend.Allocate(kBlockBytes, memory), memory);
    PoolBlock& block = *added;
    const std::lock_guard<std::mutex> lock(m_blocks->mutex);
    m_blocks->blocks[size_t(memory)].push_back(std::move(added));
    return std::make_shared<PooledAllocation>(m_blocks, block, block.TakeUntouched(units), units);
}

uint64_t BlockPool::ReservedBytes() const {
    const std::lock_guard<std::mutex> lock(m_blocks->mutex);
    uint64_t blocks = 0;
    for (const std::vector<std::unique_ptr<PoolBlock>>& typed : m_blocks->blocks) {
        blocks += typed.size();
    }
    return blocks * kBlockBytes;
}

} // namespace chrono_compute::device

// SPDX-License-Identifier: BSD-3-Clause
#include "chrono_compute/device/memory/block_pool.h"

#include <algorithm>
#include <array>
#include <map>
#include <mutex>
#include <optional>
#include <set>
#include <utility>
#include <vector>

#include "chrono_compute/device/backends/backend.h"

namespace chrono_compute::device {
namespace {

constexpr uint64_t kUnitBytes = 256;
constexpr uint64_t kBlockBytes = uint64_t(64) << 20;
constexpr uint32_t kBlockUnits = uint32_t(kBlockBytes / kUnitBytes);
constexpr size_t kMemoryTypes = size_t(MemoryType::Shared) + 1;

uint32_t CountUnits(uint64_t bytes) {
    return uint32_t(std::max<uint64_t>((bytes + kUnitBytes - 1) / kUnitBytes, 1));
}

uint32_t FindHighestBit(uint32_t bits) {
    uint32_t highest = 0;
    while (bits >>= 1) {
        ++highest;
    }
    return highest;
}

uint32_t FindLowestBit(uint32_t bits) {
    uint32_t lowest = 0;
    while ((bits & 1u) == 0) {
        bits >>= 1;
        ++lowest;
    }
    return lowest;
}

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
        if (const std::optional<Bin> bin = FindFitting(units)) {
            const uint32_t offset = *Members(*bin).begin();
            const uint32_t available = m_free.at(offset);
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
        const uint32_t offset = m_untouched;
        m_untouched += units;
        m_taken += units;
        return TakenRange{offset, true};
    }

    void Give(uint32_t offset, uint32_t units) {
        m_taken -= units;
        uint32_t start = offset;
        uint32_t end = offset + units;

        const auto after = m_free.find(end);
        if (after != m_free.end()) {
            const uint32_t afterUnits = after->second;
            Remove(end, afterUnits);
            end += afterUnits;
        }

        const auto following = m_free.lower_bound(start);
        if (following != m_free.begin()) {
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
    static constexpr uint32_t kSecondLevelBits = 4;
    static constexpr uint32_t kSecondLevels = 1u << kSecondLevelBits;
    static constexpr uint32_t kFirstLevels = 32 - kSecondLevelBits + 1;

    struct Bin {
        uint32_t first = 0;
        uint32_t second = 0;
    };

    static Bin Classify(uint32_t units) {
        if (units < kSecondLevels) {
            return {0, units};
        }
        const uint32_t highest = FindHighestBit(units);
        return {highest - kSecondLevelBits + 1,
                (units >> (highest - kSecondLevelBits)) - kSecondLevels};
    }

    std::optional<Bin> FindFitting(uint32_t units) const {
        const uint32_t roundedUp =
            units < kSecondLevels ? units
                                  : units + (1u << (FindHighestBit(units) - kSecondLevelBits)) - 1;
        const Bin smallest = Classify(roundedUp);

        const uint32_t sameFirstLevel =
            m_secondLevelMaps[smallest.first] & (~0u << smallest.second);
        if (sameFirstLevel != 0) {
            return Bin{smallest.first, FindLowestBit(sameFirstLevel)};
        }

        const uint32_t higherFirstLevels = m_firstLevelMap & (~0u << (smallest.first + 1));
        if (higherFirstLevels == 0) {
            return std::nullopt;
        }
        const uint32_t first = FindLowestBit(higherFirstLevels);
        return Bin{first, FindLowestBit(m_secondLevelMaps[first])};
    }

    std::set<uint32_t>& Members(Bin bin) {
        return m_bins[bin.first * kSecondLevels + bin.second];
    }

    void Insert(uint32_t offset, uint32_t units) {
        const Bin bin = Classify(units);
        m_free.emplace(offset, units);
        Members(bin).insert(offset);
        m_secondLevelMaps[bin.first] |= 1u << bin.second;
        m_firstLevelMap |= 1u << bin.first;
    }

    void Remove(uint32_t offset, uint32_t units) {
        const Bin bin = Classify(units);
        m_free.erase(offset);
        std::set<uint32_t>& members = Members(bin);
        members.erase(offset);
        if (!members.empty()) {
            return;
        }

        m_secondLevelMaps[bin.first] &= ~(1u << bin.second);
        if (m_secondLevelMaps[bin.first] == 0) {
            m_firstLevelMap &= ~(1u << bin.first);
        }
    }

    std::shared_ptr<const Allocation> m_memory;
    MemoryType m_type;
    uint32_t m_untouched = 0;
    uint32_t m_taken = 0;
    std::map<uint32_t, uint32_t> m_free;
    std::array<std::set<uint32_t>, kFirstLevels * kSecondLevels> m_bins;
    uint32_t m_firstLevelMap = 0;
    std::array<uint32_t, kFirstLevels> m_secondLevelMaps{};
};

struct PooledBlocks {
    void Return(PoolBlock& block, uint32_t offset, uint32_t units) {
        const std::lock_guard<std::mutex> lock(mutex);
        block.Give(offset, units);
        if (!block.Unused()) {
            return;
        }

        std::vector<std::unique_ptr<PoolBlock>>& typed = blocks[size_t(block.Type())];
        const auto unused = std::count_if(typed.begin(), typed.end(),
                                          [](const auto& held) { return held->Unused(); });
        if (unused > 1) {
            typed.erase(std::find_if(typed.begin(), typed.end(),
                                     [&](const auto& held) { return held.get() == &block; }));
        }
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
        const uint64_t start = uint64_t(taken.offset) * kUnitBytes;
        const Allocation& memory = block.Memory();
        address = memory.address + start;
        bytes = uint64_t(units) * kUnitBytes;
        if (!memory.host.empty()) {
            host = memory.host.subspan(size_t(start), size_t(bytes));
        }
        zeroed = taken.fresh && memory.zeroed;
    }

    ~PooledAllocation() override {
        m_pool->Return(m_block, m_offset, m_units);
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
    const uint32_t units = CountUnits(bytes);
    const std::lock_guard<std::mutex> lock(m_blocks->mutex);
    std::vector<std::unique_ptr<PoolBlock>>& typed = m_blocks->blocks[size_t(memory)];
    for (const std::unique_ptr<PoolBlock>& block : typed) {
        if (const std::optional<TakenRange> taken = block->Take(units)) {
            return std::make_shared<PooledAllocation>(m_blocks, *block, *taken, units);
        }
    }

    typed.push_back(std::make_unique<PoolBlock>(m_backend.Allocate(kBlockBytes, memory), memory));
    PoolBlock& block = *typed.back();
    return std::make_shared<PooledAllocation>(m_blocks, block, *block.Take(units), units);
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

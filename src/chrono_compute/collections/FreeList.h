// SPDX-License-Identifier: BSD-3-Clause

#pragma once

#include <cstdint>
#include <memory>
#include <optional>

#include "chrono_compute/collections/FreeListData.h"
#include "chrono_compute/runtime/array/Array.h"
#include "chrono_compute/runtime/utils/ItemCount.h"

namespace chrono_compute {

class ScopedMemoryLabel;

class FreeList {
  public:
    FreeList(int32_t capacity, const Stream& stream);

    uint64_t GetId() const;
    const Device& GetDevice() const;
    int32_t GetCapacity() const;

    int32_t GetFreeCount(const Stream& stream) const;
    int32_t GetUsedCount(const Stream& stream) const;
    int32_t GetFailedAcquireCount(const Stream& stream) const;
    int32_t GetFailedReleaseCount(const Stream& stream) const;

    void Reset(const Stream& stream);
    bool Grow(const Stream& stream);

    void Acquire(
        const Array<int32_t>& indices,
        const Stream& stream,
        const std::optional<utils::ItemCount>& index_count = std::nullopt
    );
    void Release(
        const Array<int32_t>& indices,
        const Stream& stream,
        const std::optional<utils::ItemCount>& index_count = std::nullopt
    );

  private:
    struct State;

    FreeList(const ScopedMemoryLabel& label, int32_t capacity, const Stream& stream);

    void FillFrom(int32_t first_slot, const Stream& stream);
    void StoreFreeCount(int32_t free_count, const Stream& stream);

    std::shared_ptr<State> m_state;
};

}  // namespace chrono_compute

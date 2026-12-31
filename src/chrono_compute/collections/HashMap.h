// SPDX-License-Identifier: BSD-3-Clause

#pragma once

#include <cstdint>
#include <memory>
#include <optional>

#include "chrono_compute/collections/HashMapData.h"
#include "chrono_compute/runtime/array/Array.h"
#include "chrono_compute/runtime/utils/ItemCount.h"

namespace chrono_compute {

class ScopedMemoryLabel;

class HashMap {
  public:
    HashMap(int32_t capacity, const Stream& stream);

    uint64_t GetId() const;
    const Device& GetDevice() const;
    int32_t GetCapacity() const;
    int32_t GetTableSize() const;

    int32_t GetCount(const Stream& stream) const;
    int32_t GetFailedCount(const Stream& stream) const;
    bool HasOverflowed(const Stream& stream) const;

    void Clear(const Stream& stream);
    void Rebuild(const Stream& stream);
    bool Grow(const Stream& stream);

    void Insert(
        const Array<uint64_t>& keys,
        const Array<int32_t>& values,
        const Stream& stream,
        const std::optional<utils::ItemCount>& key_count = std::nullopt
    );
    void Find(
        const Array<uint64_t>& keys,
        const Array<int32_t>& values,
        const Stream& stream,
        int32_t missing_value = -1,
        const std::optional<utils::ItemCount>& key_count = std::nullopt
    ) const;
    void Erase(
        const Array<uint64_t>& keys,
        const Stream& stream,
        const std::optional<utils::ItemCount>& key_count = std::nullopt
    );

  private:
    struct State;

    HashMap(const ScopedMemoryLabel& label, int32_t capacity, const Stream& stream);

    void InsertEntries(
        const Array<uint32_t>& key_words,
        const Array<int32_t>& values,
        const Stream& stream
    );
    bool HasOverflowed(const HashMapData& data) const;

    std::shared_ptr<State> m_state;
};

}  // namespace chrono_compute

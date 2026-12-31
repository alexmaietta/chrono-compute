// SPDX-License-Identifier: BSD-3-Clause

#include "chrono_compute/collections/HashMap.h"

#include <algorithm>

#include "HashMapBatches_kernels.h"
#include "chrono_compute/runtime/core/Error.h"
#include "chrono_compute/runtime/device/MemoryReport.h"
#include "chrono_compute/runtime/device/Stream.h"
#include "chrono_compute/runtime/device/TypedKernel.h"
#include "chrono_compute/runtime/utils/LimitItems.h"

namespace chrono_compute {

namespace {

constexpr const char* memory_label = "hash map";

constexpr int32_t largest_hash_map_capacity = 1 << 28;

int32_t MeasureTable(int32_t capacity)
{
    if (capacity < 0 || capacity > largest_hash_map_capacity)
        throw ArgumentError(
            "A hash map holds 0 to {} keys, not {}", largest_hash_map_capacity, capacity
        );

    constexpr int32_t slots_per_key = 2;
    int32_t size = 1;
    while (size < slots_per_key * capacity)
        size *= 2;
    return size;
}

Array<uint32_t> CreateKeyWords(int32_t table_size, const Device& device)
{
    const int32_t words_per_key = device.GetBackend().GetInfo().has_64_bit_compare_exchange
                                      ? whole_key_word_count
                                      : split_key_word_count;
    return Empty<uint32_t>({table_size * words_per_key}, device);
}

void RequireMatchingValues(const Array<uint64_t>& keys, const Array<int32_t>& values)
{
    if (values.GetSize() != keys.GetSize())
        throw ArgumentError(
            "A hash map needs one value for each of its {} keys, not {}",
            keys.GetSize(),
            values.GetSize()
        );
}

}  // namespace

struct HashMap::State {
    int32_t capacity;
    Array<uint32_t> key_words;
    Array<int32_t> values;
    Array<HashMapData> data;
};

HashMap::HashMap(int32_t capacity, const Stream& stream)
    : HashMap(ScopedMemoryLabel(memory_label), capacity, stream)
{
}

HashMap::HashMap(const ScopedMemoryLabel&, int32_t capacity, const Stream& stream)
{
    const Device& device = stream.GetDevice();
    const int32_t table_size = MeasureTable(capacity);
    m_state = std::make_shared<State>(State{
        capacity,
        CreateKeyWords(table_size, device),
        Empty<int32_t>({table_size}, device),
        Empty<HashMapData>({1}, device)
    });
    Clear(stream);
}

uint64_t HashMap::GetId() const
{
    return m_state->data.GetPtr().address;
}

const Device& HashMap::GetDevice() const
{
    return m_state->data.GetDevice();
}

int32_t HashMap::GetCapacity() const
{
    return m_state->capacity;
}

int32_t HashMap::GetTableSize() const
{
    return static_cast<int32_t>(m_state->values.GetSize());
}

int32_t HashMap::GetCount(const Stream& stream) const
{
    return m_state->data.ReadItem(stream).live_count;
}

int32_t HashMap::GetFailedCount(const Stream& stream) const
{
    return m_state->data.ReadItem(stream).failed_count;
}

bool HashMap::HasOverflowed(const Stream& stream) const
{
    return HasOverflowed(m_state->data.ReadItem(stream));
}

void HashMap::Clear(const Stream& stream)
{
    constexpr uint32_t empty_key_word = 0xFFFFFFFF;
    m_state->key_words.Fill(empty_key_word, stream);
    m_state->data.Assign(
        {{m_state->key_words.GetPtr(), m_state->values.GetPtr(), GetTableSize(), 0, 0, 0}}, stream
    );
}

void HashMap::Rebuild(const Stream& stream)
{
    const ScopedMemoryLabel label(memory_label);
    const Array<uint32_t> key_words = Clone(m_state->key_words, stream);
    const Array<int32_t> values = Clone(m_state->values, stream);
    Clear(stream);
    InsertEntries(key_words, values, stream);
}

bool HashMap::Grow(const Stream& stream)
{
    const ScopedMemoryLabel label(memory_label);
    const HashMapData data = m_state->data.ReadItem(stream);
    if (!HasOverflowed(data))
        return false;

    const int64_t needed = int64_t{data.live_count} + data.failed_count;
    if (needed <= m_state->capacity)
    {
        Rebuild(stream);
        return true;
    }

    const int64_t grown = std::max(needed, int64_t{m_state->capacity} + m_state->capacity / 2);
    if (grown > largest_hash_map_capacity)
        throw ArgumentError(
            "A hash map holds at most {} keys, not {}", largest_hash_map_capacity, grown
        );

    const Array<uint32_t> key_words = m_state->key_words;
    const Array<int32_t> values = m_state->values;
    const int32_t table_size = MeasureTable(static_cast<int32_t>(grown));
    m_state->key_words = CreateKeyWords(table_size, GetDevice());
    m_state->values = Empty<int32_t>({table_size}, GetDevice());
    m_state->capacity = static_cast<int32_t>(grown);
    Clear(stream);
    InsertEntries(key_words, values, stream);
    return true;
}

void HashMap::Insert(
    const Array<uint64_t>& keys,
    const Array<int32_t>& values,
    const Stream& stream,
    const std::optional<utils::ItemCount>& key_count
)
{
    RequireSameDevice(GetDevice(), stream.GetDevice());
    RequireSameDevice(GetDevice(), keys.GetDevice());
    RequireSameDevice(GetDevice(), values.GetDevice());
    RequireMatchingValues(keys, values);

    const ItemLimit items = utils::LimitItems(key_count, keys.GetSize(), stream);
    if (items.capacity == 0)
        return;

    const int32_t thread_count =
        LimitThreadCount(InsertHashMapKeys.variants.normal, items.capacity);
    Launch(
        InsertHashMapKeys,
        thread_count,
        {GetId(), keys, values, {items.count, items.capacity, items.padding}, thread_count},
        stream
    );
}

void HashMap::Find(
    const Array<uint64_t>& keys,
    const Array<int32_t>& values,
    const Stream& stream,
    int32_t missing_value,
    const std::optional<utils::ItemCount>& key_count
) const
{
    RequireSameDevice(GetDevice(), stream.GetDevice());
    RequireSameDevice(GetDevice(), keys.GetDevice());
    RequireSameDevice(GetDevice(), values.GetDevice());
    RequireMatchingValues(keys, values);

    const ItemLimit items = utils::LimitItems(key_count, keys.GetSize(), stream);
    if (items.capacity == 0)
        return;

    const int32_t thread_count = LimitThreadCount(FindHashMapKeys.code, items.capacity);
    Launch(
        FindHashMapKeys,
        thread_count,
        {GetId(), keys, values, missing_value, items, thread_count},
        stream
    );
}

void HashMap::Erase(
    const Array<uint64_t>& keys,
    const Stream& stream,
    const std::optional<utils::ItemCount>& key_count
)
{
    RequireSameDevice(GetDevice(), stream.GetDevice());
    RequireSameDevice(GetDevice(), keys.GetDevice());

    const ItemLimit items = utils::LimitItems(key_count, keys.GetSize(), stream);
    if (items.capacity == 0)
        return;

    const int32_t thread_count = LimitThreadCount(EraseHashMapKeys.variants.normal, items.capacity);
    Launch(
        EraseHashMapKeys,
        thread_count,
        {GetId(), keys, {items.count, items.capacity, items.padding}, thread_count},
        stream
    );
}

void HashMap::InsertEntries(
    const Array<uint32_t>& key_words,
    const Array<int32_t>& values,
    const Stream& stream
)
{
    const int32_t entry_count = static_cast<int32_t>(values.GetSize());
    const int32_t thread_count =
        LimitThreadCount(InsertHashMapEntries.variants.normal, entry_count);
    Launch(
        InsertHashMapEntries,
        thread_count,
        {GetId(), key_words.GetPtr(), values.GetPtr(), entry_count, thread_count},
        stream
    );
}

bool HashMap::HasOverflowed(const HashMapData& data) const
{
    return data.failed_count > 0 || data.occupied_count > m_state->capacity;
}

}  // namespace chrono_compute

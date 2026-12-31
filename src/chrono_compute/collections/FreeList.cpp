// SPDX-License-Identifier: BSD-3-Clause

#include "chrono_compute/collections/FreeList.h"

#include <algorithm>

#include "FreeListBatches_kernels.h"
#include "chrono_compute/runtime/core/Error.h"
#include "chrono_compute/runtime/device/MemoryReport.h"
#include "chrono_compute/runtime/device/Stream.h"
#include "chrono_compute/runtime/device/TypedKernel.h"
#include "chrono_compute/runtime/utils/LimitItems.h"

namespace chrono_compute {

namespace {

constexpr const char* memory_label = "free list";

constexpr int32_t largest_free_list_capacity = 1 << 30;

int32_t RequireCapacity(int64_t capacity)
{
    if (capacity < 0 || capacity > largest_free_list_capacity)
        throw ArgumentError(
            "A free list holds 0 to {} indices, not {}", largest_free_list_capacity, capacity
        );
    return static_cast<int32_t>(capacity);
}

}  // namespace

struct FreeList::State {
    Array<int32_t> stack;
    Array<FreeListData> data;
};

FreeList::FreeList(int32_t capacity, const Stream& stream)
    : FreeList(ScopedMemoryLabel(memory_label), capacity, stream)
{
}

FreeList::FreeList(const ScopedMemoryLabel&, int32_t capacity, const Stream& stream)
    : m_state(
          std::make_shared<State>(State{
              Empty<int32_t>({RequireCapacity(capacity)}, stream.GetDevice()),
              Empty<FreeListData>({1}, stream.GetDevice())
          })
      )
{
    Reset(stream);
}

uint64_t FreeList::GetId() const
{
    return m_state->data.GetPtr().address;
}

const Device& FreeList::GetDevice() const
{
    return m_state->data.GetDevice();
}

int32_t FreeList::GetCapacity() const
{
    return static_cast<int32_t>(m_state->stack.GetSize());
}

int32_t FreeList::GetFreeCount(const Stream& stream) const
{
    return m_state->data.ReadItem(stream).free_count;
}

int32_t FreeList::GetUsedCount(const Stream& stream) const
{
    return GetCapacity() - GetFreeCount(stream);
}

int32_t FreeList::GetFailedAcquireCount(const Stream& stream) const
{
    return m_state->data.ReadItem(stream).failed_acquire_count;
}

int32_t FreeList::GetFailedReleaseCount(const Stream& stream) const
{
    return m_state->data.ReadItem(stream).failed_release_count;
}

void FreeList::Reset(const Stream& stream)
{
    FillFrom(0, stream);
    StoreFreeCount(GetCapacity(), stream);
}

bool FreeList::Grow(const Stream& stream)
{
    const ScopedMemoryLabel label(memory_label);
    const FreeListData data = m_state->data.ReadItem(stream);
    if (data.failed_acquire_count == 0)
        return false;

    const int32_t capacity = GetCapacity();
    const int64_t needed = int64_t{capacity} - data.free_count + data.failed_acquire_count;
    if (needed <= capacity)
    {
        StoreFreeCount(data.free_count, stream);
        return false;
    }

    const int32_t grown = RequireCapacity(std::max(needed, int64_t{capacity} + capacity / 2));

    const Array<int32_t> stack = Empty<int32_t>({grown}, GetDevice());
    if (data.free_count > 0)
        Copy(stack, m_state->stack, stream, 0, 0, static_cast<size_t>(data.free_count));
    m_state->stack = stack;
    FillFrom(data.free_count, stream);
    StoreFreeCount(data.free_count + grown - capacity, stream);
    return true;
}

void FreeList::Acquire(
    const Array<int32_t>& indices,
    const Stream& stream,
    const std::optional<utils::ItemCount>& index_count
)
{
    RequireSameDevice(GetDevice(), stream.GetDevice());
    RequireSameDevice(GetDevice(), indices.GetDevice());

    const ItemLimit items = utils::LimitItems(index_count, indices.GetSize(), stream);
    if (items.capacity == 0)
        return;

    const int32_t thread_count = LimitThreadCount(AcquireFreeIndices.code, items.capacity);
    Launch(AcquireFreeIndices, thread_count, {GetId(), indices, items, thread_count}, stream);
}

void FreeList::Release(
    const Array<int32_t>& indices,
    const Stream& stream,
    const std::optional<utils::ItemCount>& index_count
)
{
    RequireSameDevice(GetDevice(), stream.GetDevice());
    RequireSameDevice(GetDevice(), indices.GetDevice());

    const ItemLimit items = utils::LimitItems(index_count, indices.GetSize(), stream);
    if (items.capacity == 0)
        return;

    const int32_t thread_count = LimitThreadCount(ReleaseFreeIndices.code, items.capacity);
    Launch(ReleaseFreeIndices, thread_count, {GetId(), indices, items, thread_count}, stream);
}

void FreeList::FillFrom(int32_t first_slot, const Stream& stream)
{
    const int32_t capacity = GetCapacity();
    const int32_t added = std::min(capacity, capacity - first_slot);
    if (added <= 0)
        return;

    const int32_t thread_count = LimitThreadCount(FillFreeIndices.code, added);
    Launch(
        FillFreeIndices,
        thread_count,
        {m_state->stack, first_slot, capacity - 1, thread_count},
        stream
    );
}

void FreeList::StoreFreeCount(int32_t free_count, const Stream& stream)
{
    m_state->data.Assign({{m_state->stack.GetPtr(), GetCapacity(), free_count, 0, 0}}, stream);
}

}  // namespace chrono_compute

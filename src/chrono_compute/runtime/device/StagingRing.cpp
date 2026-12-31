// SPDX-License-Identifier: BSD-3-Clause

#include "chrono_compute/runtime/device/StagingRing.h"

namespace chrono_compute {

StagingRing::StagingRing(InternalMemory& memory, size_t capacity)
    : m_buffer(memory.CreateBuffer("uploads", {capacity, MemoryType::Upload}))
{
}

size_t StagingRing::GetCapacity() const
{
    return m_buffer->GetSize();
}

const IBuffer& StagingRing::GetBuffer() const
{
    return *m_buffer;
}

std::optional<size_t> StagingRing::Allocate(size_t size, uint64_t release_value)
{
    const std::optional<size_t> begin = FindSpace(size);
    if (!begin)
        return std::nullopt;

    constexpr size_t region_alignment = 16;
    m_head = (*begin + size + region_alignment - 1) / region_alignment * region_alignment;
    m_regions.push_back({*begin, m_head, release_value});
    return begin;
}

void StagingRing::Release(uint64_t completed_value)
{
    while (!m_regions.empty() && m_regions.front().release_value <= completed_value)
        m_regions.pop_front();

    if (m_regions.empty())
        m_head = 0;
}

void StagingRing::Write(size_t offset, const void* data, size_t size)
{
    m_buffer->Write(offset, data, size);
}

std::optional<size_t> StagingRing::FindSpace(size_t size) const
{
    const size_t capacity = GetCapacity();
    if (m_regions.empty())
        return size <= capacity ? std::optional<size_t>(0) : std::nullopt;

    const size_t tail = m_regions.front().begin;
    const bool is_wrapped = m_head <= tail;
    if (is_wrapped)
        return size <= tail - m_head ? std::optional<size_t>(m_head) : std::nullopt;

    if (size <= capacity - m_head)
        return m_head;
    if (size <= tail)
        return 0;
    return std::nullopt;
}

}  // namespace chrono_compute

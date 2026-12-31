// SPDX-License-Identifier: BSD-3-Clause

#include "chrono_compute/runtime/device/HostTransfers.h"

#include <algorithm>
#include <utility>

namespace chrono_compute {

namespace {

constexpr size_t transfer_capacity = 16 * 1024 * 1024;
constexpr const char* reads_label = "reads";

}  // namespace

HostTransfers::HostTransfers(std::shared_ptr<InternalMemory> memory)
    : m_memory(std::move(memory)),
      m_uploads(*m_memory, transfer_capacity),
      m_read_back(m_memory->CreateBuffer(reads_label, {transfer_capacity, MemoryType::ReadBack}))
{
}

const IBuffer& HostTransfers::GetUploads() const
{
    return m_uploads.GetBuffer();
}

IBuffer& HostTransfers::GetReadBack() const
{
    return *m_read_back;
}

std::optional<size_t> HostTransfers::StageUpload(
    const void* data,
    size_t size,
    uint64_t release_value
)
{
    const std::optional<size_t> offset = m_uploads.Allocate(size, release_value);
    if (offset)
        m_uploads.Write(*offset, data, size);
    return offset;
}

void HostTransfers::ReleaseUploads(uint64_t completed_value)
{
    m_uploads.Release(completed_value);
}

std::shared_ptr<IBuffer> HostTransfers::TakeStagedRead(size_t size)
{
    const auto is_idle = [](const std::shared_ptr<IBuffer>& staged) {
        return staged.use_count() == 1;
    };
    for (const std::shared_ptr<IBuffer>& staged : m_staged_reads)
    {
        if (is_idle(staged) && staged->GetSize() >= size)
            return staged;
    }

    m_staged_reads.erase(
        std::remove_if(m_staged_reads.begin(), m_staged_reads.end(), is_idle), m_staged_reads.end()
    );

    size_t capacity = 64 * 1024;
    while (capacity < size)
        capacity *= 2;
    m_staged_reads.push_back(m_memory->CreateBuffer(reads_label, {capacity, MemoryType::ReadBack}));
    return m_staged_reads.back();
}

}  // namespace chrono_compute

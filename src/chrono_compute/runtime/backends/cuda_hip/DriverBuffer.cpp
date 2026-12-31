// SPDX-License-Identifier: BSD-3-Clause

#include "chrono_compute/runtime/backends/cuda_hip/DriverBuffer.h"

#include <algorithm>
#include <cstring>
#include <utility>

namespace chrono_compute {

DriverBuffer::DriverBuffer(std::shared_ptr<const DriverContext> context, const BufferDesc& desc)
    : m_context(std::move(context)),
      m_size(desc.size)
{
    constexpr size_t smallest_allocation = 1;
    const size_t allocated_size = std::max(desc.size, smallest_allocation);
    if (desc.memory_type == MemoryType::DeviceLocal)
    {
        m_address = m_context->Allocate(allocated_size);
        return;
    }

    void* mapped = nullptr;
    m_context->Call(m_context->GetApi().allocate_host, &mapped, allocated_size, 0u);
    m_mapped = static_cast<std::byte*>(mapped);
    m_address = reinterpret_cast<uint64_t>(mapped);
}

DriverBuffer::~DriverBuffer()
{
    if (m_mapped)
        m_context->CallOrWarn(m_context->GetApi().free_host, m_mapped);
    else
        m_context->Free(m_address);
}

size_t DriverBuffer::GetSize() const
{
    return m_size;
}

uint64_t DriverBuffer::GetDeviceAddress() const
{
    return m_address;
}

SharedMemory DriverBuffer::ShareMemory() const
{
    throw UnsupportedError(
        "{} cannot share this buffer with other APIs", m_context->GetTarget().alias
    );
}

void DriverBuffer::Write(size_t offset, const void* data, size_t size)
{
    std::memcpy(GetMappedRange(offset, size), data, size);
}

void DriverBuffer::Read(size_t offset, void* data, size_t size) const
{
    std::memcpy(data, GetMappedRange(offset, size), size);
}

std::byte* DriverBuffer::GetMappedRange(size_t offset, size_t size) const
{
    if (!m_mapped)
        throw ArgumentError("Only upload and read-back buffers can be accessed from the host");

    RequireRange(*this, offset, size);
    return m_mapped + offset;
}

}  // namespace chrono_compute

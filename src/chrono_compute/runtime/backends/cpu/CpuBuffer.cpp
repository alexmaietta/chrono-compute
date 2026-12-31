// SPDX-License-Identifier: BSD-3-Clause

#include "chrono_compute/runtime/backends/cpu/CpuBuffer.h"

#include <algorithm>
#include <cstring>
#include <new>
#include <utility>

namespace chrono_compute {

namespace {

std::shared_ptr<std::byte> Allocate(size_t size)
{
    static constexpr std::align_val_t cache_line = std::align_val_t(64);
    const size_t allocated_size = std::max<size_t>(size, 1);
    void* const memory = ::operator new(allocated_size, cache_line, std::nothrow);
    if (!memory)
        throw OutOfMemoryError("The CPU could not allocate a buffer of {} bytes", size);
    return std::shared_ptr<std::byte>(static_cast<std::byte*>(memory), [](std::byte* allocated) {
        ::operator delete(allocated, cache_line);
    });
}

}  // namespace

CpuBuffer::CpuBuffer(size_t size)
    : CpuBuffer(Allocate(size), size)
{
}

CpuBuffer::CpuBuffer(std::shared_ptr<std::byte> memory, size_t size)
    : m_memory(std::move(memory)),
      m_size(size)
{
}

size_t CpuBuffer::GetSize() const
{
    return m_size;
}

uint64_t CpuBuffer::GetDeviceAddress() const
{
    return reinterpret_cast<uint64_t>(m_memory.get());
}

SharedMemory CpuBuffer::ShareMemory() const
{
    throw UnsupportedError("The CPU cannot share its memory with other devices");
}

void CpuBuffer::Write(size_t offset, const void* data, size_t size)
{
    RequireRange(*this, offset, size);
    if (size > 0)
        std::memcpy(m_memory.get() + offset, data, size);
}

void CpuBuffer::Read(size_t offset, void* data, size_t size) const
{
    RequireRange(*this, offset, size);
    if (size > 0)
        std::memcpy(data, m_memory.get() + offset, size);
}

}  // namespace chrono_compute

// SPDX-License-Identifier: BSD-3-Clause

#include "chrono_compute/runtime/backends/metal/MetalBuffer.h"

#include <cstring>
#include <utility>

namespace chrono_compute {

namespace {

MTL::ResourceOptions DescribeMemory(MemoryType type)
{
    switch (type)
    {
    case MemoryType::DeviceLocal:
        return MTL::ResourceStorageModePrivate;
    case MemoryType::Upload:
        return MTL::ResourceStorageModeShared | MTL::ResourceCPUCacheModeWriteCombined;
    case MemoryType::ReadBack:
        return MTL::ResourceStorageModeShared;
    }
    throw ArgumentError("Unknown memory type {}", static_cast<int>(type));
}

}  // namespace

MetalBuffer::MetalBuffer(std::shared_ptr<const MetalContext> context, const BufferDesc& desc)
    : m_context(std::move(context)),
      m_desc(desc),
      m_handle(m_context->Allocate(desc.size, DescribeMemory(desc.memory_type)))
{
}

MetalBuffer::~MetalBuffer()
{
    m_context->RemoveMemory(*m_handle.get());
}

size_t MetalBuffer::GetSize() const
{
    return m_desc.size;
}

uint64_t MetalBuffer::GetDeviceAddress() const
{
    return m_handle->gpuAddress();
}

SharedMemory MetalBuffer::ShareMemory() const
{
    throw UnsupportedError("{} cannot share its buffers with other APIs", m_context->GetAlias());
}

void MetalBuffer::Write(size_t offset, const void* data, size_t size)
{
    std::memcpy(GetMappedRange(offset, size), data, size);
}

void MetalBuffer::Read(size_t offset, void* data, size_t size) const
{
    std::memcpy(data, GetMappedRange(offset, size), size);
}

const MTL::Buffer& MetalBuffer::GetHandle() const
{
    return *m_handle.get();
}

std::byte* MetalBuffer::GetMappedRange(size_t offset, size_t size) const
{
    if (m_desc.memory_type == MemoryType::DeviceLocal)
        throw ArgumentError("Only upload and read-back buffers can be accessed from the host");

    RequireRange(*this, offset, size);
    return static_cast<std::byte*>(m_handle->contents()) + offset;
}

}  // namespace chrono_compute

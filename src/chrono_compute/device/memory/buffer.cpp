// SPDX-License-Identifier: BSD-3-Clause
#include "chrono_compute/device/memory/buffer.h"

#include <utility>

#include <fmt/format.h>

#include "chrono_compute/device/device.h"
#include "chrono_compute/device/memory/buffer_access.h"
#include "chrono_compute/util/error.h"

namespace chrono_compute::device {

Buffer::Buffer(Ref<Device> device, BufferDesc desc, std::shared_ptr<const Allocation> storage,
               uint64_t storageOffset)
    : m_device(std::move(device)), m_desc(std::move(desc)), m_storage(std::move(storage)),
      m_storageOffset(storageOffset) {}

Buffer::~Buffer() = default;

Device& Buffer::GetDevice() const {
    return *m_device;
}

uint64_t Buffer::Bytes() const {
    return m_desc.bytes;
}

MemoryType Buffer::Memory() const {
    return m_desc.memory;
}

std::string_view Buffer::Label() const {
    return m_desc.label;
}

uint64_t Buffer::Address() const {
    return m_storage->address + m_storageOffset;
}

util::Span<std::byte> Buffer::HostView() const {
    if (m_desc.memory == MemoryType::Device) {
        throw util::Error(
            fmt::format("buffer \"{}\" is device memory, which the host can't see", m_desc.label));
    }
    return m_storage->host.subspan(m_storageOffset, m_desc.bytes);
}

BufferRange Buffer::Slice(uint64_t offset, uint64_t bytes) {
    return BufferRange(Ref<Buffer>(this), offset, bytes);
}

BufferRange Buffer::All() {
    return Slice(0, m_desc.bytes);
}

ExportedMemory Buffer::Export() const {
    util::ThrowUnimplemented("Buffer::Export");
}

Ref<Buffer> BufferAccess::Create(Ref<Device> device, BufferDesc desc,
                                 std::shared_ptr<const Allocation> storage,
                                 uint64_t storageOffset) {
    return Ref<Buffer>(
        new Buffer(std::move(device), std::move(desc), std::move(storage), storageOffset));
}

const std::shared_ptr<const Allocation>& BufferAccess::Storage(const BufferRange& range) {
    return range.GetBuffer().m_storage;
}

Location BufferAccess::Locate(const BufferRange& range) {
    const Buffer& buffer = range.GetBuffer();
    return {*buffer.m_storage, buffer.m_storageOffset + range.Offset()};
}

BufferRange::BufferRange(Ref<Buffer> buffer, uint64_t offset, uint64_t bytes)
    : m_buffer(std::move(buffer)), m_offset(offset), m_bytes(bytes) {
    if (!m_buffer) {
        throw util::Error("a buffer range needs a buffer");
    }

    const uint64_t size = m_buffer->Bytes();
    if (offset > size || bytes > size - offset) {
        throw util::Error(fmt::format("{} bytes at offset {} run past the end of buffer \"{}\", "
                                      "which holds {}",
                                      bytes, offset, m_buffer->Label(), size));
    }
}

Buffer& BufferRange::GetBuffer() const {
    return *m_buffer;
}

uint64_t BufferRange::Offset() const {
    return m_offset;
}

uint64_t BufferRange::Bytes() const {
    return m_bytes;
}

uint64_t BufferRange::Address() const {
    return m_buffer->Address() + m_offset;
}

util::Span<std::byte> BufferRange::HostView() const {
    return m_buffer->HostView().subspan(m_offset, m_bytes);
}

BufferRange BufferRange::Slice(uint64_t offset, uint64_t bytes) const {
    if (offset > m_bytes || bytes > m_bytes - offset) {
        throw util::Error(fmt::format("{} bytes at offset {} run past the end of a {}-byte range",
                                      bytes, offset, m_bytes));
    }
    return BufferRange(m_buffer, m_offset + offset, bytes);
}

bool BufferRange::Precedes(const BufferRange& next) const {
    return m_buffer == next.m_buffer && m_offset + m_bytes == next.m_offset;
}

BufferRange BufferRange::Join(const BufferRange& next) const {
    if (!Precedes(next)) {
        throw util::Error(
            "buffer ranges only join when the second starts where the first ends in one buffer");
    }
    return BufferRange(m_buffer, m_offset, m_bytes + next.m_bytes);
}

} // namespace chrono_compute::device

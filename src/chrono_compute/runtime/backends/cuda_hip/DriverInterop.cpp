// SPDX-License-Identifier: BSD-3-Clause

#include "chrono_compute/runtime/backends/cuda_hip/DriverInterop.h"

#include <utility>
#include <vector>

#include "chrono_compute/runtime/core/Error.h"
#include "chrono_compute/runtime/core/Logger.h"

namespace chrono_compute {

namespace {

uint64_t MapMemory(const std::shared_ptr<const DriverContext>& context, const SharedMemory& memory)
{
    const auto block = memory.block->attachments.FindOrCreate<DriverMappedBlock>([&] {
        return new DriverMappedBlock(context, *memory.block);
    });
    return block->GetAddress() + memory.offset;
}

}  // namespace

DriverExternalBuffer::DriverExternalBuffer(
    uint64_t address,
    size_t size,
    std::shared_ptr<const void> owner
)
    : m_address(address),
      m_size(size),
      m_owner(std::move(owner))
{
}

size_t DriverExternalBuffer::GetSize() const
{
    return m_size;
}

uint64_t DriverExternalBuffer::GetDeviceAddress() const
{
    return m_address;
}

SharedMemory DriverExternalBuffer::ShareMemory() const
{
    throw UnsupportedError("Memory another library owns cannot be shared with other APIs");
}

void DriverExternalBuffer::Write(size_t, const void*, size_t)
{
    throw ArgumentError("Only upload and read-back buffers can be accessed from the host");
}

void DriverExternalBuffer::Read(size_t, void*, size_t) const
{
    throw ArgumentError("Only upload and read-back buffers can be accessed from the host");
}

DriverMappedBlock::DriverMappedBlock(
    std::shared_ptr<const DriverContext> context,
    SharedBlock& block
)
    : m_context(std::move(context))
{
    Import(block);
    Map(block.size);
}

DriverMappedBlock::~DriverMappedBlock()
{
    const DriverApi& api = m_context->GetApi();
    m_context->CallOrWarn(api.free, m_address);
    m_context->CallOrWarn(api.imports->destroy_import, m_import);
}

uint64_t DriverMappedBlock::GetAddress() const
{
    return m_address;
}

void DriverMappedBlock::Import(SharedBlock& block)
{
#if defined(_WIN32)
    constexpr int opaque_handle = 2;
#else
    constexpr int opaque_handle = 1;
#endif
    constexpr unsigned dedicated = 1;
    DriverMemoryImport desc = {};
    desc.type = opaque_handle;
    desc.handle.native = block.handle.Get();
    desc.size = block.size;
    desc.flags = block.is_dedicated ? dedicated : 0;

    const DriverImportApi& imports = *m_context->GetApi().imports;
    m_context->Call(imports.import_memory, &m_import, &desc);

    SharedHandle imported = std::move(block.handle);
    if (imports.handle_owner == HandleOwner::Driver)
        imported.Release();
}

void DriverMappedBlock::Map(size_t size)
{
    DriverMemoryMapping desc = {};
    desc.size = size;

    const DriverApi& api = m_context->GetApi();
    const int code = m_context->Try(api.imports->map_memory, &m_address, m_import, &desc);
    if (code != 0)
        m_context->CallOrWarn(api.imports->destroy_import, m_import);
    api.Check(code, api.imports->map_memory.name);
}

DriverReleaseQueue::DriverReleaseQueue(std::shared_ptr<const DriverContext> context)
    : m_context(std::move(context))
{
}

DriverReleaseQueue::~DriverReleaseQueue()
{
    if (!m_pending.empty())
        m_context->CallOrWarn(m_context->GetApi().synchronize);
}

void DriverReleaseQueue::Hold(std::shared_ptr<const void> resource) noexcept
{
    try
    {
        auto event = std::make_unique<DriverEvent>(m_context, DriverEventKind::Order);
        if (event->TryRecordContext())
        {
            const std::lock_guard<std::mutex> lock(m_mutex);
            m_pending.push_back({std::move(event), std::move(resource)});
            return;
        }
    }
    catch (const DriverError& error)
    {
        LogWarning("Shared memory is released after waiting for the device, {}", error.what());
    }
    m_context->CallOrWarn(m_context->GetApi().synchronize);
}

void DriverReleaseQueue::ReleaseCompleted()
{
    std::vector<Release> completed;
    const std::lock_guard<std::mutex> lock(m_mutex);
    while (!m_pending.empty() && m_pending.front().event->IsComplete())
    {
        completed.push_back(std::move(m_pending.front()));
        m_pending.pop_front();
    }
}

void DriverReleaseQueue::Synchronize()
{
    std::deque<Release> pending;
    {
        const std::lock_guard<std::mutex> lock(m_mutex);
        pending.swap(m_pending);
    }
    for (const Release& release : pending)
        release.event->Synchronize();
}

DriverMappedMemory::DriverMappedMemory(
    std::shared_ptr<const DriverContext> context,
    std::shared_ptr<DriverReleaseQueue> releases,
    std::shared_ptr<const IBuffer> buffer
)
    : m_context(std::move(context)),
      m_releases(std::move(releases)),
      m_buffer(std::move(buffer)),
      m_address(MapMemory(m_context, m_buffer->ShareMemory()))
{
}

DriverMappedMemory::DriverMappedMemory(
    std::shared_ptr<const DriverContext> context,
    uint64_t address
)
    : m_context(std::move(context)),
      m_address(address)
{
}

DriverMappedMemory::~DriverMappedMemory()
{
    if (m_releases)
        m_releases->Hold(std::move(m_buffer));
}

int DriverMappedMemory::GetOrdinal() const
{
    return m_context->GetTarget().ordinal;
}

uint64_t DriverMappedMemory::GetAddress() const
{
    return m_address;
}

void DriverMappedMemory::CopyFrom(uint64_t source, size_t size, void* stream) const
{
    m_context->Call(m_context->GetApi().copy_memory, m_address, source, size, stream);
}

}  // namespace chrono_compute

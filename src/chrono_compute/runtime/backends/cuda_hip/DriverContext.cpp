// SPDX-License-Identifier: BSD-3-Clause

#include "chrono_compute/runtime/backends/cuda_hip/DriverContext.h"

#include <utility>

namespace chrono_compute {

DriverContext::DriverContext(std::shared_ptr<const DriverVendor> vendor, DriverTarget target)
    : m_vendor(std::move(vendor)),
      m_target(std::move(target)),
      m_handle(RetainHandle()),
      m_memory_pool(SetUpMemoryPool()),
      m_transfers(CreateStream(0))
{
    ApplyReportedCacheFetchSize();
}

DriverContext::~DriverContext()
{
    CallOrWarn(GetApi().synchronize);
    m_transfers.reset();
    GetApi().Warn(
        GetApi().release_context.call(m_target.device),
        GetApi().release_context.name,
        m_target.alias
    );
}

const DriverApi& DriverContext::GetApi() const
{
    return m_vendor->api;
}

const DriverCompiler& DriverContext::GetCompiler() const
{
    return m_vendor->get_compiler();
}

const DriverTarget& DriverContext::GetTarget() const
{
    return m_target;
}

void* DriverContext::GetHandle() const
{
    return m_handle;
}

std::shared_ptr<void> DriverContext::CreateStream(int priority) const
{
    constexpr unsigned independent_of_default_stream = 1;
    void* handle = nullptr;
    Call(GetApi().create_stream, &handle, independent_of_default_stream, priority);

    std::shared_ptr<void> stream(handle, [this](void* unused) { DestroyStream(unused); });
    const std::lock_guard<std::mutex> lock(m_streams_mutex);
    m_streams[handle] = stream;
    return stream;
}

std::shared_ptr<void> DriverContext::ShareStream(void* stream) const
{
    const std::lock_guard<std::mutex> lock(m_streams_mutex);
    const auto found = m_streams.find(stream);
    if (found != m_streams.end())
    {
        if (std::shared_ptr<void> shared = found->second.lock())
            return shared;
    }
    return std::shared_ptr<void>(stream, [](void*) {});
}

void DriverContext::DestroyStream(void* stream) const noexcept
{
    {
        const std::lock_guard<std::mutex> lock(m_streams_mutex);
        m_streams.erase(stream);
    }
    CallOrWarn(GetApi().destroy_stream, stream);
}

uint64_t DriverContext::Allocate(size_t size) const
{
    uint64_t address = 0;
    if (!m_memory_pool)
    {
        Call(GetApi().allocate, &address, size);
        return address;
    }

    Call(GetApi().allocate_pooled, &address, size, m_transfers.get());
    Call(GetApi().synchronize_stream, m_transfers.get());
    return address;
}

void DriverContext::Free(uint64_t address) const noexcept
{
    if (m_memory_pool)
        CallOrWarn(GetApi().free_pooled, address, m_transfers.get());
    else
        CallOrWarn(GetApi().free, address);
}

void DriverContext::Write(uint64_t target, const void* data, size_t size) const
{
    Call(GetApi().copy_to_device, target, data, size, m_transfers.get());
    Call(GetApi().synchronize_stream, m_transfers.get());
}

void* DriverContext::RetainHandle() const
{
    void* handle = nullptr;
    GetApi().Call(GetApi().retain_context, &handle, m_target.device);
    return handle;
}

void* DriverContext::SetUpMemoryPool() const
{
    void* pool = nullptr;
    if (GetApi().get_pool.call(&pool, m_target.device) != 0)
        return nullptr;

    constexpr int release_threshold_attribute = 4;
    uint64_t never_release = UINT64_MAX;
    Call(GetApi().set_pool_attribute, pool, release_threshold_attribute, &never_release);
    return pool;
}

void DriverContext::ApplyReportedCacheFetchSize() const
{
    const std::optional<DriverLimitApi>& limits = GetApi().limits;
    if (!limits)
        return;

    constexpr int cache_fetch_size_limit = 5;
    size_t fetch_size = 0;
    if (Try(limits->get_limit, &fetch_size, cache_fetch_size_limit) == 0)
        CallOrWarn(limits->set_limit, cache_fetch_size_limit, fetch_size);
}

}  // namespace chrono_compute

// SPDX-License-Identifier: BSD-3-Clause

#include "chrono_compute/runtime/device/GpuSharing.h"

#include <algorithm>
#include <utility>

#include "chrono_compute/runtime/backends/cuda_hip/CudaBackend.h"
#include "chrono_compute/runtime/backends/cuda_hip/DriverDevice.h"
#include "chrono_compute/runtime/backends/cuda_hip/HipBackend.h"
#include "chrono_compute/runtime/core/Error.h"

namespace chrono_compute {

namespace {

std::shared_ptr<const DriverContext> CreateContext(const Device& device)
{
    if (RunsOnDriver(device))
        return static_cast<const DriverDevice&>(device.GetBackend()).GetContext();

    const std::optional<SharedDriver> driver = FindSharedDriver(device);
    if (!driver)
        throw UnsupportedError("Neither CUDA nor HIP can use {}", device.GetName());
    return driver->backend->CreateContext(*driver->device);
}

void OrderCopyAfter(const Stream& stream, void* copy_stream)
{
    const FenceMark mark = stream.MarkFence();
    if (mark.fence->GetCompletedValue() < mark.value)
        GetGpuSharing(stream.GetDevice()).order->MakeWait(copy_stream, mark);
}

void OrderAfterCopy(const Stream& stream, void* copy_stream)
{
    if (const auto mark = GetGpuSharing(stream.GetDevice()).order->Signal(copy_stream))
        stream.WaitFence(*mark);
}

}  // namespace

void SharedMappings::Add(const Buffer& buffer, uint64_t address)
{
    const std::lock_guard<std::mutex> lock(m_mutex);
    const auto is_gone = [](const Mapping& mapping) { return mapping.buffer.expired(); };
    m_mappings.erase(
        std::remove_if(m_mappings.begin(), m_mappings.end(), is_gone), m_mappings.end()
    );
    m_mappings.push_back({address, buffer.GetSize(), buffer.GetState()});
}

std::optional<BufferPosition> SharedMappings::Find(uint64_t address) const
{
    const std::lock_guard<std::mutex> lock(m_mutex);
    for (const Mapping& mapping : m_mappings)
    {
        const bool holds_address =
            address >= mapping.address && address - mapping.address < mapping.size;
        const std::shared_ptr<BufferState> state = holds_address ? mapping.buffer.lock() : nullptr;
        if (state)
            return BufferPosition{Buffer(state), address - mapping.address};
    }
    return std::nullopt;
}

GpuSharing::GpuSharing(const Device& device)
    : context(CreateContext(device)),
      order(CreateDriverOrder(context, device.GetBackend())),
      copy_stream(context->CreateStream(0)),
      releases(std::make_shared<DriverReleaseQueue>(context))
{
}

bool RunsOnDriver(const Device& device)
{
    const BackendKind kind = device.GetBackendKind();
    return kind == BackendKind::Cuda || kind == BackendKind::Hip;
}

std::optional<SharedDriver> FindSharedDriver(const Device& device)
{
    const std::optional<PciAddress>& address = device.GetBackend().GetInfo().pci_address;
    if (!address)
        return std::nullopt;

    for (const DriverBackend* backend : {&GetCudaBackend(), &GetHipBackend()})
    {
        for (const DriverDeviceDesc& candidate : backend->ListDevices())
        {
            if (candidate.info.pci_address == address)
                return SharedDriver{backend, &candidate};
        }
    }
    return std::nullopt;
}

GpuSharing& GetGpuSharing(const Device& device)
{
    return *device.GetAttachments().FindOrCreate<GpuSharing>([&] {
        return new GpuSharing(device);
    });
}

std::shared_ptr<const DriverMappedMemory> MapBuffer(const Buffer& buffer)
{
    return buffer.GetState()->attachments.FindOrCreate<DriverMappedMemory>([&] {
        const Device& device = buffer.GetDevice();
        GpuSharing& sharing = GetGpuSharing(device);
        if (RunsOnDriver(device))
            return new DriverMappedMemory(sharing.context, buffer.GetAddress());

        sharing.releases->ReleaseCompleted();
        auto mapped = std::make_unique<DriverMappedMemory>(
            sharing.context, sharing.releases, buffer.GetState()->backend
        );
        sharing.mappings.Add(buffer, mapped->GetAddress());
        return mapped.release();
    });
}

bool ShareGpu(const Device& first, const Device& second)
{
    return first.SharesMemory(second) && FindSharedDriver(first);
}

void CopyOnSharedGpu(
    const BufferPosition& source,
    const BufferPosition& target,
    size_t size,
    const Stream& target_stream
)
{
    const Stream source_stream = source.buffer.GetDevice().GetStream();
    const std::shared_ptr<const DriverMappedMemory> from = MapBuffer(source.buffer);
    const std::shared_ptr<const DriverMappedMemory> to = MapBuffer(target.buffer);
    const GpuSharing& sharing = GetGpuSharing(target_stream.GetDevice());
    void* const copy_stream = sharing.copy_stream.get();

    OrderCopyAfter(source_stream, copy_stream);
    OrderCopyAfter(target_stream, copy_stream);
    sharing.context->Call(
        sharing.context->GetApi().copy_memory,
        to->GetAddress() + target.offset,
        from->GetAddress() + source.offset,
        size,
        copy_stream
    );
    OrderAfterCopy(source_stream, copy_stream);
    OrderAfterCopy(target_stream, copy_stream);
}

}  // namespace chrono_compute

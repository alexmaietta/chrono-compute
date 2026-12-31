// SPDX-License-Identifier: BSD-3-Clause

#include "chrono_compute/runtime/interop/Cuda.h"

#include <string>
#include <utility>

#include "chrono_compute/runtime/backends/cuda_hip/CudaBackend.h"
#include "chrono_compute/runtime/backends/cuda_hip/DriverQueue.h"
#include "chrono_compute/runtime/backends/cuda_hip/HipBackend.h"
#include "chrono_compute/runtime/core/Error.h"
#include "chrono_compute/runtime/device/GpuSharing.h"

namespace chrono_compute::cuda {

namespace {

const std::shared_ptr<const DriverContext>& RequireNativeContext(const Device& device)
{
    if (!RunsOnDriver(device))
        throw UnsupportedError("This needs a CUDA or HIP device, not '{}'", device.GetAlias());
    return GetGpuSharing(device).context;
}

}  // namespace

std::optional<int> FindOrdinal(const Device& device)
{
    const std::optional<SharedDriver> driver = FindSharedDriver(device);
    if (!driver)
        return std::nullopt;
    return driver->device->target.ordinal;
}

std::optional<BackendKind> FindDriver(const Device& device)
{
    const std::optional<SharedDriver> driver = FindSharedDriver(device);
    if (!driver)
        return std::nullopt;
    return driver->device->info.backend_kind;
}

Device FindDevice(int ordinal, BackendKind kind)
{
    const bool is_hip = kind == BackendKind::Hip;
    const DriverBackend& backend = is_hip ? GetHipBackend() : GetCudaBackend();
    const std::string alias = (is_hip ? "hip:" : "cuda:") + std::to_string(ordinal);

    const Device current = GetDevice();
    const DeviceInfo& wanted = backend.FindDevice(alias).info;
    const bool is_current = wanted.pci_address == current.GetBackend().GetInfo().pci_address;
    return is_current ? current : GetDevice(alias);
}

uint64_t GetStreamHandle(const Stream& stream)
{
    RequireNativeContext(stream.GetDevice());
    const auto& queue = static_cast<const DriverQueue&>(stream.GetBackend());
    return reinterpret_cast<uintptr_t>(queue.GetStream());
}

Stream WrapStream(const Device& device, uint64_t handle)
{
    return Stream(
        device,
        std::make_unique<DriverQueue>(RequireNativeContext(device), reinterpret_cast<void*>(handle))
    );
}

void WaitForDevice(uint64_t stream_handle, const Device& device)
{
    IDriverOrder& order = *GetGpuSharing(device).order;
    for (const FenceMark& mark : device.MarkStreams())
    {
        if (mark.fence->GetCompletedValue() < mark.value)
            order.MakeWait(reinterpret_cast<void*>(stream_handle), mark);
    }
}

void WaitForStream(const Stream& stream, uint64_t stream_handle)
{
    IDriverOrder& order = *GetGpuSharing(stream.GetDevice()).order;
    if (const auto mark = order.Signal(reinterpret_cast<void*>(stream_handle)))
        stream.WaitFence(*mark);
}

Buffer WrapBuffer(
    const Device& device,
    uint64_t ptr,
    size_t size,
    std::shared_ptr<const void> owner
)
{
    RequireNativeContext(device);
    return Buffer(device, std::make_unique<DriverExternalBuffer>(ptr, size, std::move(owner)));
}

MappedBuffer::MappedBuffer(const Buffer& buffer)
    : m_buffer(buffer),
      m_memory(MapBuffer(buffer))
{
}

const Buffer& MappedBuffer::GetBuffer() const
{
    return m_buffer;
}

int MappedBuffer::GetOrdinal() const
{
    return m_memory->GetOrdinal();
}

uint64_t MappedBuffer::GetPtr() const
{
    return m_memory->GetAddress();
}

void MappedBuffer::CopyFrom(uint64_t source, size_t size, uint64_t stream_handle) const
{
    if (size > m_buffer.GetSize())
        throw ArgumentError("Cannot copy {} bytes into a buffer of {}", size, m_buffer.GetSize());
    m_memory->CopyFrom(source, size, reinterpret_cast<void*>(stream_handle));
}

uint64_t GetImportStreamHandle(const Stream& stream)
{
    if (RunsOnDriver(stream.GetDevice()))
        return GetStreamHandle(stream);
    return reinterpret_cast<uintptr_t>(GetGpuSharing(stream.GetDevice()).copy_stream.get());
}

ImportedMemory ImportMemory(
    const Stream& stream,
    uint64_t ptr,
    size_t size,
    std::shared_ptr<const void> owner
)
{
    const Device& device = stream.GetDevice();
    if (RunsOnDriver(device))
        return {WrapBuffer(device, ptr, size, std::move(owner)), 0, true};

    const uint64_t import_stream = GetImportStreamHandle(stream);
    if (const std::optional<BufferPosition> shared = GetGpuSharing(device).mappings.Find(ptr))
    {
        WaitForStream(stream, import_stream);
        return {shared->buffer, shared->offset, true};
    }

    const Buffer copy(device, size);
    MappedBuffer(copy).CopyFrom(ptr, size, import_stream);
    WaitForStream(stream, import_stream);
    stream.RetireResource(std::move(owner));
    stream.Flush();
    return {copy, 0, false};
}

}  // namespace chrono_compute::cuda

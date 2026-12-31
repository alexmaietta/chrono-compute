// SPDX-License-Identifier: BSD-3-Clause

#include "chrono_compute/runtime/device/Buffer.h"

#include <algorithm>
#include <cstring>
#include <limits>
#include <memory>
#include <numeric>
#include <utility>
#include <vector>

#include "Fill_kernels.h"
#include "chrono_compute/runtime/backends/cpu/CpuPool.h"
#include "chrono_compute/runtime/core/Error.h"
#include "chrono_compute/runtime/device/Allocation.h"
#include "chrono_compute/runtime/device/GpuSharing.h"
#include "chrono_compute/runtime/device/Stream.h"
#include "chrono_compute/runtime/device/StreamState.h"
#include "chrono_compute/runtime/device/TypedKernel.h"

namespace chrono_compute {

namespace {

std::vector<uint32_t> RepeatValue(const void* value, size_t value_size)
{
    if (value_size == 0)
        throw ArgumentError("A fill value needs at least one byte");

    const size_t pattern_size = std::lcm(value_size, sizeof(uint32_t));
    std::vector<uint32_t> pattern(pattern_size / sizeof(uint32_t));
    std::byte* bytes = reinterpret_cast<std::byte*>(pattern.data());
    for (size_t filled = 0; filled < pattern_size; filled += value_size)
        std::memcpy(bytes + filled, value, value_size);
    return pattern;
}

template <typename Element>
ArrayView<Element> DescribeRange(const Buffer& buffer, size_t offset, size_t size)
{
    const bool fits_in_buffer = offset <= buffer.GetSize() && size <= buffer.GetSize() - offset;
    const bool is_countable = size / sizeof(Element) <= std::numeric_limits<int32_t>::max();
    if (!fits_in_buffer || !is_countable)
        throw ArgumentError(
            "Cannot fill {} bytes at offset {} of a buffer of {}", size, offset, buffer.GetSize()
        );

    const int32_t element_count = static_cast<int32_t>(size / sizeof(Element));
    return {{buffer.GetAddress() + offset}, {element_count}, {sizeof(Element)}};
}

template <typename Element, typename Parameters>
void LaunchFill(
    const TypedKernel<Parameters>& kernel,
    const ArrayView<Element>& target,
    const ArrayView<uint32_t>& pattern,
    const Stream& stream
)
{
    const int32_t block_size = static_cast<int32_t>(kernel.code.block_shape[0]);
    const int32_t thread_count =
        std::min(target.shape[0], static_cast<int32_t>(portable_group_count) * block_size);

    Launch(kernel, thread_count, {target, pattern, thread_count}, stream);
}

std::shared_ptr<IBuffer> Allocate(const Device& device, size_t size)
{
    if (const auto sharing = device.GetAttachments().Find<GpuSharing>())
        sharing->releases->ReleaseCompleted();

    const BufferDesc desc = {size, MemoryType::DeviceLocal};
    return AllocateMemory(device, [&]() -> std::shared_ptr<IBuffer> {
        device.RequireMemory(size);
        std::unique_ptr<IBuffer> buffer = device.GetBackend().CreateBuffer(desc);
        const auto release = [record = device.RecordMemory(size)](IBuffer* unused) {
            delete unused;
        };
        return {buffer.release(), release};
    });
}

void RepeatPattern(std::byte* target, size_t size, const std::vector<uint32_t>& pattern)
{
    constexpr size_t largest_run = 4096;
    size_t filled = std::min(pattern.size() * sizeof(uint32_t), size);
    std::memcpy(target, pattern.data(), filled);

    size_t run = filled;
    while (filled < size)
    {
        const size_t copied = std::min(run, size - filled);
        std::memcpy(target + filled, target, copied);
        filled += copied;
        run = run < largest_run ? filled : run;
    }
}

void FillOnPool(CpuPool& pool, std::byte* target, size_t size, const std::vector<uint32_t>& pattern)
{
    constexpr size_t smallest_chunk = 256 * 1024;
    const size_t pattern_size = pattern.size() * sizeof(uint32_t);
    const size_t chunk_size = (smallest_chunk + pattern_size - 1) / pattern_size * pattern_size;
    const size_t chunk_count = (size + chunk_size - 1) / chunk_size;
    pool.ParallelFor(static_cast<int64_t>(chunk_count), [&](int64_t chunk) {
        const size_t begin = static_cast<size_t>(chunk) * chunk_size;
        RepeatPattern(target + begin, std::min(chunk_size, size - begin), pattern);
    });
}

}  // namespace

BufferState::BufferState(const Device& buffer_device, std::shared_ptr<IBuffer> buffer)
    : device(buffer_device),
      backend(std::move(buffer))
{
}

BufferState::~BufferState()
{
    device.RetireResource(backend);
}

Buffer::Buffer(const Device& device, size_t size)
    : Buffer(std::make_shared<BufferState>(device, Allocate(device, size)))
{
}

Buffer::Buffer(const Device& device, std::unique_ptr<IBuffer> buffer)
    : m_state(std::make_shared<BufferState>(device, std::move(buffer)))
{
}

Buffer::Buffer(std::shared_ptr<BufferState> state)
    : m_state(std::move(state))
{
}

const std::shared_ptr<BufferState>& Buffer::GetState() const
{
    return m_state;
}

const Device& Buffer::GetDevice() const
{
    return m_state->device;
}

size_t Buffer::GetSize() const
{
    return m_state->backend->GetSize();
}

uint64_t Buffer::GetAddress() const
{
    return m_state->backend->GetDeviceAddress();
}

IBuffer& Buffer::GetBackend() const
{
    return *m_state->backend;
}

void Buffer::Write(size_t offset, const void* data, size_t size, const Stream& stream) const
{
    stream.CopyFromHost(*this, offset, data, size);
}

void Buffer::Read(size_t offset, void* data, size_t size, const Stream& stream) const
{
    stream.CopyToHost(*this, offset, data, size);
}

Readback Buffer::ReadAsync(size_t offset, size_t size, const Stream& stream) const
{
    return stream.CopyToHostAsync(*this, offset, size);
}

void Buffer::Fill(
    size_t offset,
    size_t size,
    const void* value,
    size_t value_size,
    const Stream& stream
) const
{
    RequireSameDevice(GetDevice(), stream.GetDevice());

    const std::vector<uint32_t> words = RepeatValue(value, value_size);
    if (stream.GetDevice().GetBackendKind() == BackendKind::Cpu)
    {
        RequireRange(GetBackend(), offset, size);
        std::byte* const target = reinterpret_cast<std::byte*>(GetAddress() + offset);
        LaunchOnCpu(
            FillComponents.code.name,
            [=](CpuPool& pool) { FillOnPool(pool, target, size, words); },
            stream
        );
        return;
    }

    const uint64_t address =
        stream.m_state->StageConstants(words.data(), words.size() * sizeof(uint32_t));
    const int32_t word_count = static_cast<int32_t>(words.size());
    const ArrayView<uint32_t> pattern = {{address}, {word_count}, {sizeof(uint32_t)}};

    const bool is_aligned = offset % sizeof(uint32_t) == 0 && size % sizeof(uint32_t) == 0;
    if (is_aligned)
        LaunchFill(FillComponents, DescribeRange<uint32_t>(*this, offset, size), pattern, stream);
    else
        LaunchFill(FillBytes, DescribeRange<uint8_t>(*this, offset, size), pattern, stream);
}

void Buffer::CopyFrom(
    const Buffer& source,
    size_t source_offset,
    size_t offset,
    size_t size,
    const Stream& stream
) const
{
    RequireSameDevice(GetDevice(), stream.GetDevice());
    if (size == 0)
        return;

    if (source.GetDevice() != GetDevice())
    {
        CopyAcrossDevices(source, source_offset, offset, size, stream);
        return;
    }

    const BufferCopy copy = {source.GetBackend(), source_offset, GetBackend(), offset, size};
    stream.m_state->CopyBuffer(copy);
}

void Buffer::CopyAcrossDevices(
    const Buffer& source,
    size_t source_offset,
    size_t offset,
    size_t size,
    const Stream& stream
) const
{
    if (stream.IsCapturing())
        throw UnsupportedError("Copies between devices cannot be captured");
    RequireRange(source.GetBackend(), source_offset, size);
    RequireRange(GetBackend(), offset, size);

    if (ShareGpu(source.GetDevice(), GetDevice()))
        CopyOnSharedGpu({source, source_offset}, {*this, offset}, size, stream);
    else
        CopyThroughHost(source, source_offset, offset, size, stream);
}

void Buffer::CopyThroughHost(
    const Buffer& source,
    size_t source_offset,
    size_t offset,
    size_t size,
    const Stream& stream
) const
{
    constexpr size_t chunk_capacity = 16 * 1024 * 1024;
    const Stream source_stream = source.GetDevice().GetStream();
    std::vector<std::byte> chunk(std::min(size, chunk_capacity));
    for (size_t copied = 0; copied < size; copied += chunk.size())
    {
        const size_t chunk_size = std::min(size - copied, chunk.size());
        source.Read(source_offset + copied, chunk.data(), chunk_size, source_stream);
        Write(offset + copied, chunk.data(), chunk_size, stream);
    }
}

}  // namespace chrono_compute

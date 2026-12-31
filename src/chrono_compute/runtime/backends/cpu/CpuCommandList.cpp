// SPDX-License-Identifier: BSD-3-Clause

#include "chrono_compute/runtime/backends/cpu/CpuCommandList.h"

#include <algorithm>
#include <cstring>
#include <utility>

#include "chrono_compute/runtime/core/Error.h"

namespace chrono_compute {

namespace {

[[noreturn]] void RefuseTextures()
{
    throw UnsupportedError("The CPU has no textures");
}

template <typename T>
T* Locate(const IBuffer& buffer, size_t offset)
{
    return reinterpret_cast<T*>(buffer.GetDeviceAddress() + offset);
}

void Copy(CpuPool& pool, const CpuCopy& copy)
{
    constexpr size_t chunk_size = 1024 * 1024;
    const bool overlaps =
        copy.source < copy.target + copy.size && copy.target < copy.source + copy.size;
    if (overlaps || copy.size <= chunk_size)
    {
        std::memmove(copy.target, copy.source, copy.size);
        return;
    }

    const size_t chunk_count = (copy.size - 1) / chunk_size + 1;
    pool.ParallelFor(static_cast<int64_t>(chunk_count), [&](int64_t chunk) {
        const size_t begin = static_cast<size_t>(chunk) * chunk_size;
        const size_t size = std::min(chunk_size, copy.size - begin);
        std::memcpy(copy.target + begin, copy.source + begin, size);
    });
}

}  // namespace

CpuCommandList::CpuCommandList(QueueKind kind)
    : ICommandList(kind)
{
}

bool CpuCommandList::IsEmpty() const
{
    return m_steps.empty();
}

void CpuCommandList::BeginLabel(const char*) {}

void CpuCommandList::EndLabel() {}

void CpuCommandList::RunTask(CpuTask task)
{
    RequireKernelQueue("CPU tasks");
    m_steps.push_back(std::move(task));
}

void CpuCommandList::Play(CpuPool& pool) const
{
    RequireClosable();

    for (size_t next = 0; next < m_steps.size();)
    {
        const Step& step = m_steps[next++];
        const auto* condition = std::get_if<CpuCondition>(&step);
        if (!condition)
            Play(step, pool);
        else if (*condition->predicate == 0)
            next = condition->end;
    }
}

void CpuCommandList::Record(const BufferCopy& copy)
{
    m_steps.push_back(
        CpuCopy{
            Locate<std::byte>(copy.target, copy.target_offset),
            Locate<const std::byte>(copy.source, copy.source_offset),
            copy.size
        }
    );
}

void CpuCommandList::Record(const BufferToTextureCopy&)
{
    RefuseTextures();
}

void CpuCommandList::Record(const TextureToBufferCopy&)
{
    RefuseTextures();
}

void CpuCommandList::Record(const TextureToTextureCopy&)
{
    RefuseTextures();
}

void CpuCommandList::Record(const KernelDispatch& dispatch)
{
    constexpr size_t alignment = alignof(std::max_align_t);
    const std::byte* const parameters = static_cast<const std::byte*>(dispatch.parameters);
    const size_t offset = (m_parameters.size() + alignment - 1) / alignment * alignment;
    m_parameters.resize(offset);
    m_parameters.insert(m_parameters.end(), parameters, parameters + dispatch.parameter_size);

    CpuLaunch launch = {
        static_cast<const CpuKernel&>(dispatch.kernel), dispatch.group_count, offset, nullptr
    };
    if (const std::optional<IndirectGroupCount>& group_count = dispatch.indirect_group_count)
        launch.indirect_group_count =
            Locate<const std::array<uint32_t, 3>>(group_count->buffer, group_count->offset);
    m_steps.push_back(launch);
}

void CpuCommandList::Record(const RenderPass&)
{
    throw UnsupportedError("The CPU cannot draw");
}

void CpuCommandList::RecordClear(ITexture&)
{
    RefuseTextures();
}

void CpuCommandList::RecordTimestamp(ITimestamp& timestamp)
{
    m_steps.push_back(CpuTimeRecord{static_cast<CpuTimestamp&>(timestamp)});
}

void CpuCommandList::RecordConditionBegin(const ConditionalPredicate& predicate)
{
    m_open_condition = m_steps.size();
    m_steps.push_back(
        CpuCondition{Locate<const uint32_t>(predicate.buffer, predicate.offset), m_open_condition}
    );
}

void CpuCommandList::RecordConditionEnd()
{
    std::get<CpuCondition>(m_steps[m_open_condition]).end = m_steps.size();
}

void CpuCommandList::Play(const Step& step, CpuPool& pool) const
{
    if (const auto* copy = std::get_if<CpuCopy>(&step))
        Copy(pool, *copy);
    else if (const auto* launch = std::get_if<CpuLaunch>(&step))
        launch->kernel.Run(
            pool,
            launch->indirect_group_count ? *launch->indirect_group_count : launch->group_count,
            m_parameters.data() + launch->parameters
        );
    else if (const auto* record = std::get_if<CpuTimeRecord>(&step))
        record->timestamp.Record();
    else if (const auto* task = std::get_if<CpuTask>(&step))
        (*task)(pool);
}

}  // namespace chrono_compute

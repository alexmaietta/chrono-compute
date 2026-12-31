// SPDX-License-Identifier: BSD-3-Clause

#include "chrono_compute/runtime/backends/cuda_hip/DriverCommandList.h"

#include <algorithm>
#include <optional>
#include <utility>

#include "chrono_compute/runtime/backends/cuda_hip/DriverTexture.h"

namespace chrono_compute {

namespace {

bool IsCapturable(const DriverStep& step, bool has_dynamic_graphs)
{
    const auto* command = std::get_if<DriverCommand>(&step);
    if (!command)
        return has_dynamic_graphs;
    if (std::holds_alternative<DriverTimeRecord>(*command))
        return false;

    const auto* launch = std::get_if<DriverLaunch>(command);
    const bool is_indirect = launch && launch->indirect_group_count;
    return !is_indirect || has_dynamic_graphs;
}

}  // namespace

DriverCommandList::DriverCommandList(
    std::shared_ptr<const DriverContext> context,
    std::shared_ptr<DriverGraphSetters> graph_setters,
    QueueKind kind,
    CommandListUsage usage
)
    : ICommandList(kind),
      m_context(std::move(context)),
      m_graph_setters(std::move(graph_setters)),
      m_usage(usage)
{
}

bool DriverCommandList::IsEmpty() const
{
    return m_steps.empty();
}

void DriverCommandList::Record(const BufferCopy& copy)
{
    m_steps.push_back(
        DriverCopy{
            copy.target.GetDeviceAddress() + copy.target_offset,
            copy.source.GetDeviceAddress() + copy.source_offset,
            copy.size
        }
    );
}

void DriverCommandList::Record(const BufferToTextureCopy& copy)
{
    const auto& target = static_cast<const DriverTexture&>(copy.target);
    m_steps.push_back(
        target.DescribeWrite(copy.source.GetDeviceAddress() + copy.source_offset, copy.region)
    );
}

void DriverCommandList::Record(const TextureToBufferCopy& copy)
{
    const auto& source = static_cast<const DriverTexture&>(copy.source);
    m_steps.push_back(
        source.DescribeRead(copy.target.GetDeviceAddress() + copy.target_offset, copy.region)
    );
}

void DriverCommandList::Record(const TextureToTextureCopy& copy)
{
    const auto& source = static_cast<const DriverTexture&>(copy.source);
    const auto& target = static_cast<const DriverTexture&>(copy.target);
    for (uint32_t level = 0; level < target.GetDesc().mip_count; ++level)
        m_steps.push_back(target.DescribeLevelCopy(source, level));
}

void DriverCommandList::Record(const RenderPass&)
{
    throw UnsupportedError("CUDA and HIP cannot draw");
}

void DriverCommandList::RecordClear(ITexture& texture)
{
    const auto& target = static_cast<const DriverTexture&>(texture);
    const TextureDesc& desc = target.GetDesc();
    const size_t largest_level = MeasureLevel(desc, 0);
    const uint64_t zeros = m_zeros
                               .emplace_back(
                                   std::make_unique<DriverBuffer>(
                                       m_context, BufferDesc{largest_level, MemoryType::DeviceLocal}
                                   )
                               )
                               ->GetDeviceAddress();

    m_steps.push_back(DriverFill{zeros, largest_level});
    for (uint32_t level = 0; level < desc.mip_count; ++level)
        m_steps.push_back(target.DescribeWrite(zeros, DescribeLevelRegion(desc, level)));
}

void DriverCommandList::Record(const KernelDispatch& dispatch)
{
    constexpr size_t largest_tail_padding = 8;
    const std::byte* parameters = static_cast<const std::byte*>(dispatch.parameters);
    const size_t offset = m_parameters.size();
    m_parameters.insert(m_parameters.end(), parameters, parameters + dispatch.parameter_size);
    m_parameters.resize(m_parameters.size() + largest_tail_padding);

    std::optional<uint64_t> indirect_group_count;
    if (const std::optional<IndirectGroupCount>& indirect = dispatch.indirect_group_count)
        indirect_group_count = indirect->buffer.GetDeviceAddress() + indirect->offset;

    m_steps.push_back(
        DriverLaunch{
            static_cast<const DriverKernel&>(dispatch.kernel),
            dispatch.group_count,
            indirect_group_count,
            offset
        }
    );
}

void DriverCommandList::RecordTimestamp(ITimestamp& timestamp)
{
    m_steps.push_back(DriverTimeRecord{static_cast<DriverTimestamp&>(timestamp)});
}

void DriverCommandList::RecordConditionBegin(const ConditionalPredicate& predicate)
{
    m_open_condition = m_steps.size();
    m_steps.push_back(
        DriverCondition{predicate.buffer.GetDeviceAddress() + predicate.offset, m_open_condition}
    );
}

void DriverCommandList::RecordConditionEnd()
{
    std::get<DriverCondition>(m_steps[m_open_condition]).end = m_steps.size();
}

void DriverCommandList::BeginLabel(const char*) {}

void DriverCommandList::EndLabel() {}

void DriverCommandList::Submit(void* stream)
{
    RequireClosable();

    if (m_usage == CommandListUsage::Replay)
        std::call_once(m_replay_built, [&] { BuildReplay(stream); });
    Play(stream);
}

bool DriverCommandList::FitsInGraph(size_t first, size_t end) const
{
    const bool has_dynamic_graphs = m_context->GetApi().dynamic_graphs.has_value();
    return std::all_of(m_steps.begin() + first, m_steps.begin() + end, [&](const DriverStep& step) {
        return IsCapturable(step, has_dynamic_graphs);
    });
}

void DriverCommandList::BuildReplay(void* stream)
{
    size_t first = 0;
    size_t body_end = 0;
    for (size_t next = 0; next < m_steps.size();)
    {
        const auto* condition = std::get_if<DriverCondition>(&m_steps[next]);
        const size_t end = condition ? condition->end : next + 1;
        const bool fits = FitsInGraph(next, end);
        if (!fits || next == body_end)
        {
            AddReplayRange(first, next);
            first = fits ? next : next + 1;
        }
        if (condition && !fits)
            body_end = condition->end;
        next = fits ? end : next + 1;
    }
    AddReplayRange(first, m_steps.size());

    for (const DriverReplayRange& range : m_replay)
        range.graph->Upload(stream);
}

void DriverCommandList::AddReplayRange(size_t first, size_t end)
{
    constexpr size_t fewest_steps = 2;
    if (first + fewest_steps <= end)
        m_replay.push_back({first, end, BuildGraph(first, end)});
}

std::unique_ptr<DriverGraph> DriverCommandList::BuildGraph(size_t first, size_t end) const
{
    DriverGraphCapture capture(m_context, *m_graph_setters);
    for (size_t next = first; next < end;)
    {
        const DriverStep& step = m_steps[next++];
        if (const auto* command = std::get_if<DriverCommand>(&step))
        {
            Capture(*command, capture);
            continue;
        }

        const DriverCondition& condition = std::get<DriverCondition>(step);
        capture.BeginCondition(condition.predicate);
        for (; next < condition.end; ++next)
            Capture(std::get<DriverCommand>(m_steps[next]), capture);
        capture.EndCondition();
    }
    return capture.End();
}

void DriverCommandList::Capture(const DriverCommand& command, DriverGraphCapture& capture) const
{
    const auto* launch = std::get_if<DriverLaunch>(&command);
    const bool is_indirect = launch && launch->indirect_group_count;
    if (!is_indirect)
    {
        Play(command, capture.GetStream());
        return;
    }

    std::vector<void*> parameters = ListParameters(*launch);
    capture.LaunchIndirect(
        launch->kernel, launch->group_count, *launch->indirect_group_count, parameters.data()
    );
}

void DriverCommandList::Play(void* stream) const
{
    std::optional<uint64_t> unmet_predicate;
    auto range = m_replay.begin();
    for (size_t next = 0; next < m_steps.size();)
    {
        while (range != m_replay.end() && range->first < next)
            ++range;
        if (range != m_replay.end() && range->first == next)
        {
            range->graph->Launch(stream);
            unmet_predicate.reset();
            next = range->end;
            continue;
        }

        const DriverStep& step = m_steps[next++];
        if (const auto* command = std::get_if<DriverCommand>(&step))
        {
            Play(*command, stream);
            unmet_predicate.reset();
            continue;
        }

        const DriverCondition& condition = std::get<DriverCondition>(step);
        if (unmet_predicate == condition.predicate || !IsMet(condition, stream))
        {
            unmet_predicate = condition.predicate;
            next = condition.end;
        }
    }
}

void DriverCommandList::Play(const DriverCommand& command, void* stream) const
{
    std::visit([&](const auto& chosen) { Play(chosen, stream); }, command);
}

void DriverCommandList::Play(const DriverCopy& copy, void* stream) const
{
    if (copy.size > 0)
        m_context->Call(
            m_context->GetApi().copy_memory, copy.target, copy.source, copy.size, stream
        );
}

void DriverCommandList::Play(const DriverBoxCopy& copy, void* stream) const
{
    m_context->Call(m_context->GetApi().textures->copy_box, &copy, stream);
}

void DriverCommandList::Play(const DriverFill& fill, void* stream) const
{
    constexpr unsigned char zero = 0;
    m_context->Call(m_context->GetApi().fill_memory, fill.target, zero, fill.size, stream);
}

void DriverCommandList::Play(const DriverLaunch& launch, void* stream) const
{
    const std::array<uint32_t, 3> group_count =
        launch.indirect_group_count
            ? ReadToHost<std::array<uint32_t, 3>>(*launch.indirect_group_count, stream)
            : launch.group_count;
    const auto& [group_x, group_y, group_z] = group_count;
    const auto& [block_x, block_y, block_z] = launch.kernel.GetBlockShape();
    const bool is_empty = group_x == 0 || group_y == 0 || group_z == 0;
    if (is_empty)
        return;

    std::vector<void*> parameters = ListParameters(launch);
    constexpr unsigned shared_memory = 0;
    void** const packed_parameters = nullptr;
    m_context->Call(
        m_context->GetApi().launch_kernel,
        launch.kernel.GetFunction(),
        group_x,
        group_y,
        group_z,
        block_x,
        block_y,
        block_z,
        shared_memory,
        stream,
        parameters.data(),
        packed_parameters
    );
}

void DriverCommandList::Play(const DriverTimeRecord& record, void* stream) const
{
    record.timestamp.Record(stream);
}

bool DriverCommandList::IsMet(const DriverCondition& condition, void* stream) const
{
    return ReadToHost<uint32_t>(condition.predicate, stream) != 0;
}

std::vector<void*> DriverCommandList::ListParameters(const DriverLaunch& launch) const
{
    std::vector<void*> parameters;
    for (const size_t offset : launch.kernel.GetParameterOffsets())
        parameters.push_back(
            const_cast<std::byte*>(m_parameters.data() + launch.parameters + offset)
        );
    return parameters;
}

template <typename Value>
Value DriverCommandList::ReadToHost(uint64_t source, void* stream) const
{
    Value value = {};
    m_context->Call(m_context->GetApi().copy_to_host, &value, source, sizeof(value), stream);
    m_context->Call(m_context->GetApi().synchronize_stream, stream);
    return value;
}

}  // namespace chrono_compute

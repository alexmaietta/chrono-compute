// SPDX-License-Identifier: BSD-3-Clause

#include "chrono_compute/runtime/device/CaptureRecording.h"

#include <algorithm>
#include <utility>

#include "StridedCopy_kernels.h"
#include "chrono_compute/runtime/core/Error.h"
#include "chrono_compute/runtime/device/TypedKernel.h"

namespace chrono_compute {

namespace {

ElementLayout DescribeRun(uint64_t address, int32_t unit_count, int32_t unit_size)
{
    ElementLayout layout = {};
    layout.address = address;
    std::fill(std::begin(layout.shape), std::end(layout.shape), 1);
    layout.shape[element_layout_dimension_count - 1] = unit_count;
    layout.strides[element_layout_dimension_count - 1] = unit_size;
    return layout;
}

void DispatchCopy(ICommandList& commands, const BufferCopy& copy, const CopyKernels& copies)
{
    constexpr size_t word_size = sizeof(uint32_t);
    const bool is_word_aligned = copy.source_offset % word_size == 0 &&
                                 copy.target_offset % word_size == 0 && copy.size % word_size == 0;
    const int32_t unit_size = is_word_aligned ? static_cast<int32_t>(word_size) : 1;
    const int32_t unit_count = static_cast<int32_t>(copy.size / static_cast<size_t>(unit_size));

    const uint32_t block_size = CopyElementWords.code.block_shape[0];
    const uint32_t group_count = std::min(
        (static_cast<uint32_t>(unit_count) + block_size - 1) / block_size, portable_group_count
    );

    StridedCopy run = {};
    run.target =
        DescribeRun(copy.target.GetDeviceAddress() + copy.target_offset, unit_count, unit_size);
    run.source =
        DescribeRun(copy.source.GetDeviceAddress() + copy.source_offset, unit_count, unit_size);
    run.element_size = unit_size;
    run.element_count = unit_count;
    run.thread_count = static_cast<int32_t>(group_count * block_size);
    const CopyElementWordsParameters parameters = {run};

    const IKernel& kernel = is_word_aligned ? copies.words : copies.bytes;
    commands.Dispatch({kernel, &parameters, sizeof(parameters), {group_count, 1, 1}});
}

}  // namespace

const IBuffer& CaptureRecording::Upload(InternalMemory& memory, const void* data, size_t size)
{
    std::shared_ptr<IBuffer> upload = memory.CreateBuffer("captures", {size, MemoryType::Upload});
    upload->Write(0, data, size);
    m_uploads.push_back(upload);
    return *upload;
}

RetainedResources CaptureRecording::TakeUploads()
{
    if (!m_conditionals.empty())
        throw ArgumentError("Ending a capture needs its conditionals to end first");
    return std::move(m_uploads);
}

void CaptureRecording::BeginConditional(
    ICommandList& commands,
    const ConditionalPredicate& predicate,
    const CopyKernels& copies
)
{
    if (!m_conditionals.empty())
        commands.EndConditionalDispatch();
    commands.BeginConditionalDispatch(predicate);
    m_conditionals.push_back({predicate, copies});
}

void CaptureRecording::EndConditional(ICommandList& commands)
{
    commands.EndConditionalDispatch();
    m_conditionals.pop_back();

    if (!m_conditionals.empty())
        commands.BeginConditionalDispatch(m_conditionals.back().predicate);
}

std::optional<ConditionalPredicate> CaptureRecording::FindPredicate() const
{
    if (m_conditionals.empty())
        return std::nullopt;
    return m_conditionals.back().predicate;
}

void CaptureRecording::Copy(ICommandList& commands, const BufferCopy& copy) const
{
    if (m_conditionals.empty())
        commands.CopyBuffer(copy);
    else
        DispatchCopy(commands, copy, m_conditionals.back().copies);
}

void CaptureRecording::DispatchUngated(ICommandList& commands, const KernelDispatch& dispatch) const
{
    if (m_conditionals.empty())
    {
        commands.Dispatch(dispatch);
        return;
    }

    commands.EndConditionalDispatch();
    commands.Dispatch(dispatch);
    commands.BeginConditionalDispatch(m_conditionals.back().predicate);
}

}  // namespace chrono_compute

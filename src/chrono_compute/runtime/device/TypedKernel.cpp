// SPDX-License-Identifier: BSD-3-Clause

#include "chrono_compute/runtime/device/TypedKernel.h"

#include <array>
#include <cstddef>
#include <limits>
#include <memory>
#include <optional>
#include <utility>

#include "GroupCount_kernels.h"
#include "chrono_compute/runtime/backends/cpu/CpuCommandList.h"
#include "chrono_compute/runtime/core/Error.h"
#include "chrono_compute/runtime/device/Device.h"
#include "chrono_compute/runtime/device/GpuZone.h"
#include "chrono_compute/runtime/device/Stream.h"
#include "chrono_compute/runtime/device/StreamState.h"
#include "chrono_compute/runtime/profiler/ProfilerState.h"

namespace chrono_compute {

namespace {

std::array<uint32_t, 3> CountGroups(const KernelCode& code, const std::array<uint32_t, 3>& dim)
{
    std::array<uint32_t, 3> group_count = {};
    for (size_t axis = 0; axis < dim.size(); ++axis)
    {
        const uint64_t block_size = code.block_shape[axis];
        group_count[axis] = static_cast<uint32_t>((dim[axis] + block_size - 1) / block_size);
    }
    return group_count;
}

void RequireFittingGroups(
    const KernelCode& code,
    const std::array<uint32_t, 3>& group_count,
    const Device& device
)
{
    const std::array<uint32_t, 3>& largest = device.GetBackend().GetInfo().largest_group_count;
    for (size_t axis = 0; axis < group_count.size(); ++axis)
    {
        if (group_count[axis] > largest[axis])
            throw ArgumentError(
                "A launch of {} needs {} thread groups along axis {} but {} runs at most {}, "
                "spread its threads over more axes",
                code.name,
                group_count[axis],
                axis,
                device.GetName(),
                largest[axis]
            );
    }
}

}  // namespace

class LaunchCounter {
  public:
    static Buffer WriteGroupCount(
        const LaunchSize& size,
        const std::array<uint32_t, 3>& largest_group_count,
        uint32_t block_size,
        const Stream& stream
    )
    {
        const Device& device = stream.GetDevice();
        StreamState& state = *stream.m_state;
        const std::array<uint32_t, 3>& dim = size;
        const LaunchCount& count = *size.GetCount();

        const Buffer group_count(device, sizeof(largest_group_count));
        state.Retire(std::make_shared<Buffer>(group_count));

        const WriteGroupCountParameters parameters = {
            {count.buffer.GetAddress() + count.offset},
            {state.FindEnclosingPredicate()},
            {group_count.GetAddress()},
            dim[0],
            block_size,
            largest_group_count[1],
            largest_group_count[2]
        };
        const IKernel& kernel = device.LoadKernel(chrono_compute::WriteGroupCount.code);
        state.DispatchUngated({kernel, &parameters, sizeof(parameters), {1, 1, 1}});
        return group_count;
    }
};

LaunchSize::LaunchSize(int64_t item_count)
{
    constexpr int64_t largest_count = std::numeric_limits<uint32_t>::max();
    if (item_count < 0 || item_count > largest_count)
        throw ArgumentError("A launch runs 0 to {} items, not {}", largest_count, item_count);
    m_dim = {static_cast<uint32_t>(item_count), 1, 1};
}

LaunchSize::LaunchSize(const LaunchSize& largest, LaunchCount count)
    : m_dim(largest.m_dim),
      m_count(std::move(count))
{
    RequireRange(m_count->buffer.GetBackend(), m_count->offset, sizeof(int32_t));
    if (m_count->offset % sizeof(int32_t) != 0)
        throw ArgumentError(
            "The count of a launch is an aligned int32, not at byte {}", m_count->offset
        );
}

void Launch(
    const KernelCode& code,
    const LaunchSize& size,
    const void* parameters,
    const Stream& stream,
    DispatchOrder order
)
{
    const Device& device = stream.GetDevice();
    if (const std::optional<LaunchCount>& count = size.GetCount())
        RequireSameDevice(device, count->buffer.GetDevice());
    if (size.IsEmpty())
        return;

    const std::array<uint32_t, 3> group_count = CountGroups(code, size);
    RequireFittingGroups(code, group_count, device);

    const IKernel& kernel = device.LoadKernel(code);
    std::optional<ScopedGpuZone> zone;
    if (ProfileSwitches::Get().OpensKernelZones())
        zone.emplace(ProfileName(code.name), stream);

    if (!size.GetCount())
    {
        stream.GetCommandList()->Dispatch(
            {kernel, parameters, code.parameter_size, group_count, std::nullopt, order}
        );
        return;
    }

    const Buffer counted =
        LaunchCounter::WriteGroupCount(size, group_count, code.block_shape[0], stream);
    stream.GetCommandList()->Dispatch(
        {kernel,
         parameters,
         code.parameter_size,
         group_count,
         IndirectGroupCount{counted.GetBackend(), 0},
         order}
    );
}

void LaunchOnCpu(const char* name, std::function<void(CpuPool& pool)> task, const Stream& stream)
{
    std::optional<ScopedGpuZone> zone;
    if (ProfileSwitches::Get().OpensKernelZones())
        zone.emplace(ProfileName(name), stream);

    const LockedCommandList commands = stream.GetCommandList();
    static_cast<CpuCommandList&>(*commands).RunTask(std::move(task));
}

}  // namespace chrono_compute

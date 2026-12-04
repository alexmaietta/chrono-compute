// SPDX-License-Identifier: BSD-3-Clause
#include "chrono_compute/device/backends/cpu/kernel.h"

#include <algorithm>
#include <cstdint>

#include <fmt/format.h>

#include "chrono_compute/device/backends/cpu/lanes.h"
#include "chrono_compute/device/backends/cpu/parallel.h"
#include "chrono_compute/util/error.h"
#include "chrono_compute/util/thread_pool.h"

namespace chrono_compute::device::backends::cpu {
namespace {

constexpr uint64_t kInlineThreads = uint64_t(1) << 15;
constexpr uint32_t kChunksPerThread = 4;

uint32_t Index3::* FindLongestAxis(const Groups& groups) {
    if (groups.x >= groups.y && groups.x >= groups.z) {
        return &Index3::x;
    }
    return groups.y >= groups.z ? &Index3::y : &Index3::z;
}

} // namespace

CpuKernel::CpuKernel(HostKernel host, Size3 groupSize) : m_host(host), m_groupSize(groupSize) {
    const uint64_t lanes = uint64_t(groupSize.x) * groupSize.y * groupSize.z;
    if (host.schedule == LaneSchedule::Cooperative && lanes > kMaxCooperativeLanes) {
        throw util::UnsupportedError(
            fmt::format("a kernel with group barriers or group-shared memory runs at most {} "
                        "threads per group on the CPU, not {}",
                        kMaxCooperativeLanes, lanes));
    }
}

void CpuKernel::Run(const Groups& groups, void* params) const {
    const GroupRange all{{0, 0, 0}, {groups.x, groups.y, groups.z}};
    const uint64_t groupThreads = uint64_t(m_groupSize.x) * m_groupSize.y * m_groupSize.z;
    const uint64_t threads = uint64_t(groups.x) * groups.y * groups.z * groupThreads;
    if (threads < kInlineThreads) {
        RunRange(all, params);
        return;
    }

    uint32_t Index3::* const axis = FindLongestAxis(groups);
    const uint32_t length = all.end.*axis;
    const uint32_t workers = util::ThreadPool::Shared().Size() + 1;
    const uint32_t chunks = std::min(length, workers * kChunksPerThread);
    ParallelFor(chunks, [&](uint32_t chunk) {
        GroupRange range = all;
        range.begin.*axis = uint32_t(uint64_t(length) * chunk / chunks);
        range.end.*axis = uint32_t(uint64_t(length) * (chunk + 1) / chunks);
        RunRange(range, params);
    });
}

void CpuKernel::RunRange(const GroupRange& range, void* params) const {
    switch (m_host.schedule) {
        case LaneSchedule::Sequential:
            m_host.runGroups(range, params);
            return;
        case LaneSchedule::Cooperative:
            RunCooperativeGroups({m_host.runThread, params, m_groupSize}, range);
            return;
    }
}

} // namespace chrono_compute::device::backends::cpu

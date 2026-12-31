// SPDX-License-Identifier: BSD-3-Clause

#include "chrono_compute/runtime/backends/cpu/CpuKernel.h"

#include <algorithm>
#include <chrono>

#include "chrono_compute/runtime/backends/cpu/CpuBlocks.h"

namespace chrono_compute {

namespace {

template <typename RunRange>
int64_t RunUntilWorthSharing(int64_t group_count, const RunRange& run_range)
{
    using Clock = std::chrono::steady_clock;
    constexpr std::chrono::microseconds shortest_shared_time(10);
    constexpr int64_t growth = 8;

    const Clock::time_point start = Clock::now();
    int64_t done = 0;
    int64_t size = 1;
    bool is_worth_sharing = false;
    while (done < group_count && !is_worth_sharing)
    {
        const int64_t end = std::min(done + size, group_count);
        run_range(done, end);

        done = end;
        size *= growth;
        is_worth_sharing = Clock::now() - start > shortest_shared_time;
    }
    return done;
}

template <typename RunRange>
void Share(CpuPool& pool, int64_t begin, int64_t group_count, const RunRange& run_range)
{
    constexpr int64_t chunks_per_thread = 4;
    const int64_t remaining = group_count - begin;
    const int64_t chunk_count = std::min(pool.GetThreadCount() * chunks_per_thread, remaining);

    pool.ParallelFor(chunk_count, [&](int64_t chunk) {
        run_range(
            begin + remaining * chunk / chunk_count, begin + remaining * (chunk + 1) / chunk_count
        );
    });
}

}  // namespace

CpuKernel::CpuKernel(const KernelCode& code, const CpuIndexFaults& index_faults)
    : m_name(code.name),
      m_parameter_size(code.parameter_size),
      m_module(code),
      m_globals({code.hash, index_faults, code.texture_paths})
{
}

const std::string& CpuKernel::GetName() const
{
    return m_name;
}

size_t CpuKernel::GetParameterSize() const
{
    return m_parameter_size;
}

void CpuKernel::Run(
    CpuPool& pool,
    const std::array<uint32_t, 3>& group_count,
    const std::byte* parameters
) const
{
    const auto run_range = [&](int64_t begin, int64_t end) {
        m_module.GetRunner()(
            {{group_count[0], group_count[1], group_count[2]},
             begin,
             end,
             parameters,
             &m_globals,
             &GetCpuBlockScheduler}
        );
    };

    const int64_t total = int64_t{group_count[0]} * group_count[1] * group_count[2];
    if (pool.GetThreadCount() == 1)
    {
        run_range(0, total);
        return;
    }

    const int64_t done = RunUntilWorthSharing(total, run_range);
    if (done < total)
        Share(pool, done, total, run_range);
}

}  // namespace chrono_compute

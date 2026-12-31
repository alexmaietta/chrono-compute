// SPDX-License-Identifier: BSD-3-Clause

#pragma once

#include <algorithm>
#include <cstdint>
#include <functional>

#include "chrono_compute/runtime/backends/ICommandList.h"
#include "chrono_compute/runtime/backends/KernelCode.h"
#include "chrono_compute/runtime/device/LaunchSize.h"

namespace chrono_compute {

class CpuPool;
class Stream;

inline constexpr uint32_t portable_group_count = 65535;

inline int32_t LimitThreadCount(const KernelCode& code, int32_t element_count)
{
    const uint32_t portable_thread_count = portable_group_count * code.block_shape[0];
    return std::min(element_count, static_cast<int32_t>(portable_thread_count));
}

template <typename Parameters>
struct TypedKernel {
    KernelCode code;
};

template <typename Parameters>
struct TypedShader {
    KernelCode code;
};

void Launch(
    const KernelCode& code,
    const LaunchSize& dim,
    const void* parameters,
    const Stream& stream,
    DispatchOrder order = DispatchOrder::AfterPrevious
);

void LaunchOnCpu(const char* name, std::function<void(CpuPool& pool)> task, const Stream& stream);

template <typename Parameters>
void Launch(
    const TypedKernel<Parameters>& kernel,
    const LaunchSize& dim,
    const Parameters& parameters,
    const Stream& stream
)
{
    Launch(kernel.code, dim, &parameters, stream);
}

}  // namespace chrono_compute

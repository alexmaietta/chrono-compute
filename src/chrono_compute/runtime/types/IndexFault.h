// SPDX-License-Identifier: BSD-3-Clause

#pragma once

#include "chrono_compute/runtime/types/Prelude.h"

namespace chrono_compute {

static const int32_t kernel_hash_constant = 0;
static const int32_t index_fault_binding = 0;
static const int32_t index_fault_scratch_offset = 64;
static const int32_t index_fault_scratch_size = 1024;

struct IndexFault {
    uint32_t is_raised;
    int32_t axis;
    int32_t index;
    int32_t extent;
    uint64_t kernel_hash;
};

struct ScatterOverflow {
    uint32_t demanded;
    int32_t capacity;
    int32_t thread_count;
    int32_t padding;
    uint64_t kernel_hash;
};

struct AppendOverflow {
    int32_t item_count;
    int32_t capacity;
    int32_t required_size;
    int32_t padding;
    uint64_t kernel_hash;
};

struct IndexFaultBlock {
    uint64_t address;
    IndexFault fault;
    ScatterOverflow overflow;
    AppendOverflow append_overflow;
};

#if defined(__SLANG__) &&                                                                          \
    (defined(CHRONO_COMPUTE_DEBUG) || defined(CHRONO_COMPUTE_DETERMINISTIC) ||                     \
     defined(CHRONO_COMPUTE_REPORTS))
// clang-format off
[vk::constant_id(kernel_hash_constant)] const uint64_t kernel_hash = 0;
[vk::binding(index_fault_binding, device_binding_space)] RWStructuredBuffer<IndexFaultBlock> index_fault_block;
// clang-format on
#endif

#if defined(__SLANG__) && defined(CHRONO_COMPUTE_DEBUG)
// clang-format off
int FindStrayAxis<let K : int, let M : int>(int position[K], int extents[M])
{
    [ForceUnroll]
    for (int axis = 0; axis < K; ++axis)
    {
        bool is_in_bounds = position[axis] >= 0 && position[axis] < extents[axis];
        if (!is_in_bounds)
            return axis;
    }
    return -1;
}

void RaiseIndexFault(int axis, int index, int extent)
{
    uint32_t was_raised;
    InterlockedExchange(index_fault_block[0].fault.is_raised, 1, was_raised);
    if (was_raised != 0)
        return;

    index_fault_block[0].fault.axis = axis;
    index_fault_block[0].fault.index = index;
    index_fault_block[0].fault.extent = extent;
    index_fault_block[0].fault.kernel_hash = kernel_hash;
}

uint64_t GetIndexFaultScratch()
{
    return index_fault_block[0].address + uint64_t(index_fault_scratch_offset);
}
// clang-format on
#endif

}  // namespace chrono_compute

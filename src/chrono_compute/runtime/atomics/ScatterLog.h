// SPDX-License-Identifier: BSD-3-Clause

#pragma once

#include "chrono_compute/runtime/types/DevicePointer.h"
#include "chrono_compute/runtime/types/IndexFault.h"

namespace chrono_compute {

static const uint64_t scatter_double_tag = 1;
static const int32_t no_scatter_record = -1;

struct ScatterLog {
    DevicePointer<uint64_t> targets;
    DevicePointer<uint64_t> values;
    DevicePointer<int32_t> previous;
    uint32_t record_count;
    int32_t capacity;
    int32_t thread_count;
    int32_t padding;
    uint32_t varying_target_bits[2];
};

#ifdef __SLANG__
// clang-format off
#ifdef CHRONO_COMPUTE_DETERMINISTIC
static Ptr<ScatterLog> scatter_log;
static int last_scatter_record = no_scatter_record;

uint64_t TagScatterTarget<S>(Ptr<S> address)
{
    return uint64_t(address) | (S is double ? scatter_double_tag : 0);
}

uint64_t PackScatterValue<S>(S value)
{
    if (S is double)
        return reinterpret<uint64_t>(value);
    return uint64_t(reinterpret<uint>(value));
}

S UnpackScatterValue<S>(uint64_t bits)
{
    if (S is double)
        return reinterpret<S>(bits);
    return reinterpret<S>(uint(bits));
}

void RaiseScatterOverflow(uint demanded)
{
    InterlockedMax(index_fault_block[0].overflow.demanded, demanded);
    index_fault_block[0].overflow.capacity = scatter_log.capacity;
    index_fault_block[0].overflow.thread_count = scatter_log.thread_count;
    index_fault_block[0].overflow.kernel_hash = kernel_hash;
}

bool DeferAdd<S>(Ptr<S> address, S value)
{
    uint record;
    InterlockedAdd(scatter_log.record_count, 1u, record);
    if (record >= uint(scatter_log.capacity))
    {
        RaiseScatterOverflow(record + 1);
        return false;
    }

    scatter_log.targets[record] = TagScatterTarget<S>(address);
    scatter_log.values[record] = PackScatterValue<S>(value);
    scatter_log.previous[record] = last_scatter_record;
    last_scatter_record = int(record);
    return true;
}

S ReadWithOwnAdds<S : IArithmeticAtomicable>(Ptr<S> address)
{
    S value = *address;
    uint64_t target = TagScatterTarget<S>(address);
    for (int record = last_scatter_record; record >= 0; record = scatter_log.previous[record])
    {
        if (scatter_log.targets[record] == target)
            value = value.add(UnpackScatterValue<S>(scatter_log.values[record]));
    }
    return value;
}

void ClearWithOwnAdds<S : IArithmeticAtomicable>(Ptr<S> address)
{
    *address = S(0);
    uint64_t target = TagScatterTarget<S>(address);
    for (int record = last_scatter_record; record >= 0; record = scatter_log.previous[record])
    {
        if (scatter_log.targets[record] == target)
            scatter_log.values[record] = 0;
    }
}
#else
S ReadWithOwnAdds<S : IArithmeticAtomicable>(Ptr<S> address)
{
    return *address;
}

void ClearWithOwnAdds<S : IArithmeticAtomicable>(Ptr<S> address)
{
    *address = S(0);
}
#endif
// clang-format on
#endif

}  // namespace chrono_compute

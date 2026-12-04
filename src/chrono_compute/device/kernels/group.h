// SPDX-License-Identifier: BSD-3-Clause
#pragma once

#include "chrono_compute/device/kernels/ptr.h"

#ifdef __SLANG__

namespace chrono_compute::device {

static const uint kGroupArrayFileSeed = 2246822519u;
static const uint kGroupArrayLineSeed = 2654435761u;

void GroupBarrier() {
    __target_switch {
        case cpp:
            __intrinsic_asm "::chrono_compute::device::HostGroupBarrier()";
        default:
            GroupMemoryBarrierWithGroupSync();
    }
}

Ptr<T> GroupArrayPointer<T>(uint id, uint count) {
    __target_switch {
        case cpp:
            __intrinsic_asm "::chrono_compute::device::HostGroupArray<$TR>($0, $1)";
    }
}

struct GroupArray<T, let N : int> {
    uint id;

    __subscript(uint i)->T {
        get {
            return GroupArrayPointer<T>(id, uint(N))[i];
        }
        [nonmutating] set { GroupArrayPointer<T>(id, uint(N))[i] = newValue; }
    }
}

} // namespace chrono_compute::device

#if defined(CHRONO_COMPUTE_TARGET_CPU)
#define CHRONO_COMPUTE_GROUP_SHARED(type, name, count)                                             \
    static const chrono_compute::device::GroupArray<type, count> name = {                          \
        uint(getStringHash(#name)) ^                                                               \
        (uint(getStringHash(__FILE__)) * chrono_compute::device::kGroupArrayFileSeed) ^            \
        (uint(__LINE__) * chrono_compute::device::kGroupArrayLineSeed)}
#else
#define CHRONO_COMPUTE_GROUP_SHARED(type, name, count) groupshared type name[count]
#endif

#endif

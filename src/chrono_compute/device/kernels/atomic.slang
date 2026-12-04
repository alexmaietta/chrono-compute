// SPDX-License-Identifier: BSD-3-Clause
#pragma once

#include "chrono_compute/device/kernels/shared.h"

namespace chrono_compute::device {

T AtomicAdd<T : IBitAtomicable>(__ref T target, T value) {
    __target_switch {
        case cpp:
            __intrinsic_asm "::chrono_compute::device::HostAtomicAdd($0, $1)";
        default:
            T previous;
            InterlockedAdd(target, value, previous);
            return previous;
    }
}

#if defined(CHRONO_COMPUTE_DETERMINISM) && CHRONO_COMPUTE_DETERMINISM >= 1
float AtomicAdd<let Rejected : int = 1>(__ref float target, float value) {
    static_assert(Rejected == 0, "float AtomicAdd sums in arrival order, so RunToRun and "
                                 "CrossBackend determinism reject it. Sum integers or fixed point");
    return value;
}
#else
float AtomicAdd(__ref float target, float value) {
    __target_switch {
        case cpp:
            __intrinsic_asm "::chrono_compute::device::HostAtomicAdd($0, $1)";
        default:
            float previous;
            InterlockedAdd(target, value, previous);
            return previous;
    }
}
#endif

T AtomicMin<T : IBitAtomicable>(__ref T target, T value) {
    __target_switch {
        case cpp:
            __intrinsic_asm "::chrono_compute::device::HostAtomicMin($0, $1)";
        default:
            T previous;
            InterlockedMin(target, value, previous);
            return previous;
    }
}

T AtomicMax<T : IBitAtomicable>(__ref T target, T value) {
    __target_switch {
        case cpp:
            __intrinsic_asm "::chrono_compute::device::HostAtomicMax($0, $1)";
        default:
            T previous;
            InterlockedMax(target, value, previous);
            return previous;
    }
}

T AtomicCompareExchange<T : IAtomicable>(__ref T target, T compare, T value) {
    __target_switch {
        case cpp:
            __intrinsic_asm "::chrono_compute::device::HostAtomicCompareExchange($0, $1, $2)";
        default:
            T previous;
            InterlockedCompareExchange(target, compare, value, previous);
            return previous;
    }
}

void FenceDeviceMemory() {
    __target_switch {
        case cpp:
            __intrinsic_asm "::chrono_compute::device::HostFenceDeviceMemory()";
        default:
            AllMemoryBarrier();
    }
}

} // namespace chrono_compute::device

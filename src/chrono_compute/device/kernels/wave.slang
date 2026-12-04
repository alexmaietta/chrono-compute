// SPDX-License-Identifier: BSD-3-Clause
#pragma once

#include "chrono_compute/device/kernels/shared.h"

namespace chrono_compute::device {

uint WaveSize() {
    __target_switch {
        case cpp:
            return 1u;
        default:
            return WaveGetLaneCount();
    }
}

uint WaveLane() {
    __target_switch {
        case cpp:
            return 0u;
        default:
            return WaveGetLaneIndex();
    }
}

bool WaveFirstLane() {
    __target_switch {
        case cpp:
            return true;
        default:
            return WaveIsFirstLane();
    }
}

uint4 WaveBallot(bool condition) {
    __target_switch {
        case cpp:
            return uint4(condition ? 1u : 0u, 0u, 0u, 0u);
        case cuda:
            return uint4(WaveActiveBallot(condition).x, 0u, 0u, 0u);
        default:
            return WaveActiveBallot(condition);
    }
}

uint WaveCountBits(bool condition) {
    const uint4 ballot = WaveBallot(condition);
    return countbits(ballot.x) + countbits(ballot.y) + countbits(ballot.z) + countbits(ballot.w);
}

T WaveReadLane<T : __BuiltinArithmeticType>(T value, uint lane) {
    __target_switch {
        case cpp:
            return value;
        default:
            return WaveReadLaneAt(value, lane);
    }
}

T WaveBroadcastFirst<T : __BuiltinArithmeticType>(T value) {
    __target_switch {
        case cpp:
            return value;
        default:
            return WaveReadLaneFirst(value);
    }
}

T WaveSum<T : __BuiltinIntegerType>(T value) {
    __target_switch {
        case cpp:
            return value;
        default:
            return WaveActiveSum(value);
    }
}

#if defined(CHRONO_COMPUTE_DETERMINISM) && CHRONO_COMPUTE_DETERMINISM >= 1
float WaveSum<let Rejected : int = 1>(float value) {
    static_assert(Rejected == 0, "float WaveSum adds in an order that depends on the wave size, so "
                                 "RunToRun and CrossBackend determinism reject it");
    return value;
}
#else
float WaveSum(float value) {
    __target_switch {
        case cpp:
            return value;
        default:
            return WaveActiveSum(value);
    }
}
#endif

T WaveExclusiveSum<T : __BuiltinIntegerType>(T value) {
    __target_switch {
        case cpp:
            return T(0);
        default:
            return WavePrefixSum(value);
    }
}

} // namespace chrono_compute::device

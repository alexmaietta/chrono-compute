// SPDX-License-Identifier: BSD-3-Clause
#include "chrono_compute/device/kernels/atomic.slang"
#include "chrono_compute/device/kernels/group.slang"
#include "unit/device/kernels/atomic.h"

namespace test::kernels {

using namespace chrono_compute::device;

CHRONO_COMPUTE_GROUP_SHARED(uint, groupBins, kGroupBins);

CHRONO_COMPUTE_KERNEL(CountSlots, AtomicParams, kAtomicThreads) {
    CHRONO_COMPUTE_GUARD(p.count);
    AtomicAdd(p.words[CHRONO_COMPUTE_THREAD % p.slots], 1u);
}

CHRONO_COMPUTE_KERNEL(TrackExtremes, AtomicParams, kAtomicThreads) {
    CHRONO_COMPUTE_GUARD(p.count);
    const int value = int(CHRONO_COMPUTE_THREAD) - int(p.count / 2);
    AtomicMin(p.ints[0], value);
    AtomicMax(p.ints[1], value);
    AtomicAdd(p.wide[0], uint64_t(CHRONO_COMPUTE_THREAD));
}

CHRONO_COMPUTE_KERNEL(ClaimSlots, AtomicParams, kAtomicThreads) {
    CHRONO_COMPUTE_GUARD(p.count);
    const uint claimant = CHRONO_COMPUTE_THREAD + 1u;
    if (AtomicCompareExchange(p.words[CHRONO_COMPUTE_THREAD % p.slots], 0u, claimant) == 0u) {
        FenceDeviceMemory();
        AtomicAdd(p.ints[0], 1);
    }
}

CHRONO_COMPUTE_KERNEL(SumOnes, AtomicParams, kAtomicThreads) {
    CHRONO_COMPUTE_GUARD(p.count);
    AtomicAdd(p.floats[0], 1.0f);
}

[shader("compute")][numthreads(kAtomicThreads, 1, 1)]
void CountInGroups(uniform AtomicParams p, uint3 lane : SV_GroupThreadID, uint3 group : SV_GroupID) {
    if (lane.x < kGroupBins) {
        groupBins[lane.x] = 0u;
    }
    GroupBarrier();
    AtomicAdd(groupBins[lane.x % kGroupBins], 1u);
    GroupBarrier();
    if (lane.x < kGroupBins) {
        p.words[group.x * kGroupBins + lane.x] = groupBins[lane.x];
    }
}

} // namespace test::kernels

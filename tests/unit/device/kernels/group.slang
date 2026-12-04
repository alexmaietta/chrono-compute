// SPDX-License-Identifier: BSD-3-Clause
#include "chrono_compute/device/kernels/group.slang"
#include "unit/device/kernels/group.h"

namespace test::kernels {

CHRONO_COMPUTE_GROUP_SHARED(float, sumTile, kSumThreads);
CHRONO_COMPUTE_GROUP_SHARED(float, reverseTile, kTileSide * kTileSide);

[shader("compute")][numthreads(kSumThreads, 1, 1)]
void SumGroups(uniform GroupParams p, uint3 lane : SV_GroupThreadID, uint3 group : SV_GroupID,
               uint3 thread : SV_DispatchThreadID) {
    sumTile[lane.x] = thread.x < p.count ? p.values[thread.x] : 0.0;
    chrono_compute::device::GroupBarrier();
    for (uint stride = kSumThreads / 2; stride > 0; stride >>= 1) {
        if (lane.x < stride) {
            sumTile[lane.x] = sumTile[lane.x] + sumTile[lane.x + stride];
        }
        chrono_compute::device::GroupBarrier();
    }
    if (lane.x == 0) {
        p.results[group.x] = sumTile[0];
    }
}

[shader("compute")][numthreads(kTileSide, kTileSide, 1)]
void ReverseTiles(uniform GroupParams p, uint3 lane : SV_GroupThreadID, uint3 group : SV_GroupID) {
    const uint tileThreads = kTileSide * kTileSide;
    const uint local = lane.y * kTileSide + lane.x;
    const uint base = group.x * tileThreads;
    reverseTile[local] = p.values[base + local];
    chrono_compute::device::GroupBarrier();
    p.results[base + local] = reverseTile[tileThreads - 1 - local];
}

} // namespace test::kernels

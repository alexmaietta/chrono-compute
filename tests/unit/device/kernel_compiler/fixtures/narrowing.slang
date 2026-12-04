// SPDX-License-Identifier: BSD-3-Clause
groupshared int g_narrowed[64];

[shader("compute")][numthreads(64, 1, 1)] void Narrow(uint3 thread : SV_DispatchThreadID) {
    float wide = 1.5;
    g_narrowed[thread.x] = wide;
}

# SPDX-License-Identifier: BSD-3-Clause
import chrono_compute as cc

KERNELS = """
#include "chrono_compute/runtime/atomics/Atomics.slang"

[shader("compute")]
[numthreads(64, 1, 1)]
void CountBins(uniform ArrayView<int> values,
               uniform ArrayView<int> bins,
               uniform ArrayView<Vec3> sums,
               uint3 thread: SV_DispatchThreadID)
{
    int i = int(thread.x);
    if (i >= values.shape[0])
        return;

    AtomicAdd(bins, values[i], 1);
    AtomicAdd(sums, values[i], Vec3(1.0, 0.5, float(i)));
}
"""


def test_counts_bins_from_a_runtime_kernel(device: cc.Device) -> None:
    module = cc.Module(KERNELS)
    values = cc.array([0, 2, 2, 1, 2, 0], dtype=cc.int32, device=device)
    bins = cc.zeros(3, dtype=cc.int32, device=device)
    sums = cc.zeros(3, dtype=cc.vec3, device=device)

    cc.launch(module.get_kernel("CountBins"), 6, inputs=[values, bins, sums])

    assert bins.list() == [2, 1, 3]
    assert sums.numpy().tolist() == [[2.0, 1.0, 5.0], [1.0, 0.5, 3.0], [3.0, 1.5, 7.0]]

// SPDX-License-Identifier: BSD-3-Clause

#include "chrono_compute/runtime/types/ArrayView.h"
#include "chrono_compute/runtime/types/Scalar.h"

[shader("compute")]
[numthreads(64, 1, 1)]
void FlipAndScale(uniform ArrayView<Bool> flags,
                  uniform ArrayView<Half> values,
                  uniform Half factor,
                  uint3 thread: SV_DispatchThreadID)
{
    int i = int(thread.x);
    if (i >= flags.shape[0])
        return;

    flags[i] = !flags[i];
    values[i] = values[i] * factor;
}

[shader("compute")]
[numthreads(64, 1, 1)]
void RoundAndScale(uniform ArrayView<float> values,
                   uniform BFloat16 factor,
                   uniform ArrayView<BFloat16> rounded,
                   uniform ArrayView<float> scaled,
                   uint3 thread: SV_DispatchThreadID)
{
    int i = int(thread.x);
    if (i >= values.shape[0])
        return;

    rounded[i] = values[i];
    scaled[i] = float(rounded[i]) * float(factor);
}

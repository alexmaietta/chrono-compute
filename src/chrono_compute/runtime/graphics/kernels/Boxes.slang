// SPDX-License-Identifier: BSD-3-Clause

#include "chrono_compute/runtime/types/ArrayView.h"
#include "chrono_compute/runtime/types/Vector.h"

[shader("compute")]
[numthreads(64, 1, 1)]
void PackBoxes(uniform ArrayView<Vec3> lowers,
               uniform ArrayView<Vec3> uppers,
               uniform ArrayView<Vec3, 2> boxes,
               uint3 thread: SV_DispatchThreadID)
{
    int box = int(thread.x);
    if (box >= boxes.shape[0])
        return;

    boxes[box, 0] = lowers[box];
    boxes[box, 1] = uppers[box];
}

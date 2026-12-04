// SPDX-License-Identifier: BSD-3-Clause
#include "chrono_compute/tensor/kernels/strided_copy.h"

namespace chrono_compute::tensor::kernels {

uint64_t2 FindOffsets(StridedCopyParams p, uint index) {
    uint64_t2 offsets = uint64_t2(0, 0);
    uint rest = index;
    for (uint axis = p.axes; axis > 0; --axis) {
        const uint side = p.shape[axis - 1];
        const uint coordinate = rest % side;
        rest = rest / side;
        offsets.x += uint64_t(coordinate) * p.sourceStrides[axis - 1];
        offsets.y += uint64_t(coordinate) * p.destinationStrides[axis - 1];
    }
    return offsets;
}

void CopyWord<T>(StridedCopyParams p, uint index) {
    const uint64_t2 offsets = FindOffsets(p, index);
    T* from = (T*)(p.source + offsets.x);
    T* to = (T*)(p.destination + offsets.y);
    *to = *from;
}

CHRONO_COMPUTE_KERNEL(CopyStrided8, StridedCopyParams, kCopyThreads) {
    CHRONO_COMPUTE_GUARD(p.count);
    CopyWord<uint8_t>(p, CHRONO_COMPUTE_THREAD);
}

CHRONO_COMPUTE_KERNEL(CopyStrided16, StridedCopyParams, kCopyThreads) {
    CHRONO_COMPUTE_GUARD(p.count);
    CopyWord<uint16_t>(p, CHRONO_COMPUTE_THREAD);
}

CHRONO_COMPUTE_KERNEL(CopyStrided32, StridedCopyParams, kCopyThreads) {
    CHRONO_COMPUTE_GUARD(p.count);
    CopyWord<uint>(p, CHRONO_COMPUTE_THREAD);
}

CHRONO_COMPUTE_KERNEL(CopyStrided64, StridedCopyParams, kCopyThreads) {
    CHRONO_COMPUTE_GUARD(p.count);
    CopyWord<uint64_t>(p, CHRONO_COMPUTE_THREAD);
}

CHRONO_COMPUTE_KERNEL(CopyStridedBytes, StridedCopyParams, kCopyThreads) {
    CHRONO_COMPUTE_GUARD(p.count);
    const uint64_t2 offsets = FindOffsets(p, CHRONO_COMPUTE_THREAD);
    uint8_t* from = p.source + offsets.x;
    uint8_t* to = p.destination + offsets.y;
    for (uint byte = 0; byte < p.elementBytes; ++byte) {
        to[byte] = from[byte];
    }
}

} // namespace chrono_compute::tensor::kernels

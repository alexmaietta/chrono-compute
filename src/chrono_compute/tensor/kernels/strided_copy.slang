// SPDX-License-Identifier: BSD-3-Clause
#include "chrono_compute/tensor/kernels/strided_copy.h"

namespace chrono_compute::tensor::kernels {

void CopyRun<T>(StridedCopyParams p, uint64_t run) {
    const uint inner = p.axes - 1;
    const uint64_t begin = (run % p.rowRuns) * kCopyRun;
    const uint64_t end = min(begin + kCopyRun, p.shape[inner]);

    int64_t from = 0;
    int64_t to = 0;
    uint64_t rest = run / p.rowRuns;
    for (uint axis = inner; axis > 0; --axis) {
        const uint64_t side = p.shape[axis - 1];
        const int64_t coordinate = int64_t(rest % side);
        rest = rest / side;
        from += coordinate * p.sourceStrides[axis - 1];
        to += coordinate * p.destinationStrides[axis - 1];
    }

    for (uint64_t index = begin; index < end; ++index) {
        T* source = (T*)(p.source + (from + int64_t(index) * p.sourceStrides[inner]));
        T* destination = (T*)(p.destination + (to + int64_t(index) * p.destinationStrides[inner]));
        *destination = *source;
    }
}

void CopyRuns<T>(StridedCopyParams p, uint thread) {
    for (uint64_t run = thread; run < p.runs; run += p.threads) {
        CopyRun<T>(p, run);
    }
}

CHRONO_COMPUTE_KERNEL(CopyStrided8, StridedCopyParams, kCopyThreads) {
    CopyRuns<uint8_t>(p, CHRONO_COMPUTE_THREAD);
}

CHRONO_COMPUTE_KERNEL(CopyStrided16, StridedCopyParams, kCopyThreads) {
    CopyRuns<uint16_t>(p, CHRONO_COMPUTE_THREAD);
}

CHRONO_COMPUTE_KERNEL(CopyStrided32, StridedCopyParams, kCopyThreads) {
    CopyRuns<uint>(p, CHRONO_COMPUTE_THREAD);
}

CHRONO_COMPUTE_KERNEL(CopyStrided64, StridedCopyParams, kCopyThreads) {
    CopyRuns<uint64_t>(p, CHRONO_COMPUTE_THREAD);
}

} // namespace chrono_compute::tensor::kernels

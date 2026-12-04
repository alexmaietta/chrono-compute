// SPDX-License-Identifier: BSD-3-Clause
#include "chrono_compute/tensor/kernels/strided.h"

namespace chrono_compute::tensor::kernels {

interface IElementMove {
    void Move(uint8_t* destination, uint8_t* source);
};

struct WordMove<T> : IElementMove {
    void Move(uint8_t* destination, uint8_t* source) {
        *(T*)destination = *(T*)source;
    }
};

uint64_t LoadBits(uint8_t* address, uint bytes) {
    switch (bytes) {
        case 1:
            return uint64_t(*address);
        case 2:
            return uint64_t(*(uint16_t*)address);
        case 4:
            return uint64_t(*(uint*)address);
        default:
            return *(uint64_t*)address;
    }
}

void StoreBits(uint8_t* address, uint bytes, uint64_t bits) {
    switch (bytes) {
        case 1:
            *address = uint8_t(bits);
            break;
        case 2:
            *(uint16_t*)address = uint16_t(bits);
            break;
        case 4:
            *(uint*)address = uint(bits);
            break;
        default:
            *(uint64_t*)address = bits;
            break;
    }
}

struct ConvertMove : IElementMove {
    DType sourceType;
    DType destinationType;

    void Move(uint8_t* destination, uint8_t* source) {
        const uint64_t bits = LoadBits(source, DTypeBytes(sourceType));
        StoreBits(destination, DTypeBytes(destinationType),
                  ConvertElement(bits, sourceType, destinationType));
    }
};

void WalkRun<M : IElementMove>(StridedWalk walk, M move, uint64_t run) {
    const uint inner = walk.axes - 1;
    const uint64_t begin = (run % walk.rowRuns) * kWalkRun;
    const uint64_t end = min(begin + kWalkRun, walk.shape[inner]);

    int64_t from = 0;
    int64_t to = 0;
    uint64_t rest = run / walk.rowRuns;
    for (uint axis = inner; axis > 0; --axis) {
        const uint64_t side = walk.shape[axis - 1];
        const int64_t coordinate = int64_t(rest % side);
        rest = rest / side;
        from += coordinate * walk.sourceStrides[axis - 1];
        to += coordinate * walk.destinationStrides[axis - 1];
    }

    for (uint64_t index = begin; index < end; ++index) {
        move.Move(walk.destination + (to + int64_t(index) * walk.destinationStrides[inner]),
                  walk.source + (from + int64_t(index) * walk.sourceStrides[inner]));
    }
}

void Walk<M : IElementMove>(StridedWalk walk, M move, uint thread) {
    for (uint64_t run = thread; run < walk.runs; run += walk.threads) {
        WalkRun(walk, move, run);
    }
}

CHRONO_COMPUTE_KERNEL(CopyStrided8, StridedWalk, kWalkThreads) {
    Walk(p, WordMove<uint8_t>(), CHRONO_COMPUTE_THREAD);
}

CHRONO_COMPUTE_KERNEL(CopyStrided16, StridedWalk, kWalkThreads) {
    Walk(p, WordMove<uint16_t>(), CHRONO_COMPUTE_THREAD);
}

CHRONO_COMPUTE_KERNEL(CopyStrided32, StridedWalk, kWalkThreads) {
    Walk(p, WordMove<uint>(), CHRONO_COMPUTE_THREAD);
}

CHRONO_COMPUTE_KERNEL(CopyStrided64, StridedWalk, kWalkThreads) {
    Walk(p, WordMove<uint64_t>(), CHRONO_COMPUTE_THREAD);
}

CHRONO_COMPUTE_KERNEL(ConvertStrided, ConvertParams, kWalkThreads) {
    ConvertMove move;
    move.sourceType = p.sourceType;
    move.destinationType = p.destinationType;
    Walk(p.walk, move, CHRONO_COMPUTE_THREAD);
}

} // namespace chrono_compute::tensor::kernels

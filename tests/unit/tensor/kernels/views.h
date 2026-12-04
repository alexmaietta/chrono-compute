// SPDX-License-Identifier: BSD-3-Clause
#pragma once

#include "chrono_compute/device/kernels/shared.h"
#include "chrono_compute/tensor/kernels/view.h"

namespace test::kernels {

CHRONO_COMPUTE_CONSTANT uint kViewThreads = 64;

struct ScaleViewParams {
    chrono_compute::tensor::TensorView<float, 2> source;
    chrono_compute::tensor::ScalarView<2> destination;
    float factor;
    uint padding;
};

CHRONO_COMPUTE_CHECK_SIZE(ScaleViewParams, 80);

CHRONO_COMPUTE_SHARED void ScaleElement(ScaleViewParams p, uint thread) {
    const uint row = thread / p.source.shape[1];
    const uint column = thread % p.source.shape[1];
    if (p.source.Contains(row, column)) {
        p.destination.Store(row, column, p.source.Load(row, column) * p.factor);
    }
}

} // namespace test::kernels

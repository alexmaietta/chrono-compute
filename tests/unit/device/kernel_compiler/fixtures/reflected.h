// SPDX-License-Identifier: BSD-3-Clause
#pragma once

#include "chrono_compute/device/kernels/ptr.h"
#include "chrono_compute/device/kernels/shared.h"

namespace fixture {

struct Span {
    chrono_compute::device::Ptr<float> values;
    uint count;
    uint padding;
};

struct ReflectedParams {
    Span spans[2];
    uint total;
    float scale;
};

} // namespace fixture

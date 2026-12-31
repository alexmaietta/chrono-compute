// SPDX-License-Identifier: BSD-3-Clause

#pragma once

#include "chrono_compute/runtime/array/GradArrayView.h"
#include "chrono_compute/runtime/types/ArrayView.h"
#include "chrono_compute/runtime/types/DevicePointer.h"

namespace module_test {

struct Layer {
    chrono_compute::GradArrayView<float> values;
    float factor;
    float bias;
};

struct LayerStack {
    Layer base;
    chrono_compute::ArrayView<float> offsets[2];
    chrono_compute::ArrayView<Layer> covers;
    chrono_compute::DevicePointer<Layer> varnish;
    chrono_compute::GradArrayView<float> sums;
};

}  // namespace module_test

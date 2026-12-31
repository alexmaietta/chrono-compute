// SPDX-License-Identifier: BSD-3-Clause

#pragma once

#include "chrono_compute/runtime/types/ElementLayout.h"

namespace chrono_compute::optim {

struct ParameterUpdate {
    ElementLayout parameters;
    ElementLayout grads;
    int32_t component_count;
    int32_t element_count;
    int32_t thread_count;
};

struct AdamWeights {
    float mean;
    float square;
};

struct AdamRule {
    uint64_t weights;
    float learning_rate;
    float mean_blend;
    float square_blend;
    float epsilon;
};

struct AdamMoments {
    uint64_t means;
    uint64_t squares;
};

struct DescentRule {
    float learning_rate;
    float weight_decay;
};

struct MomentumRule {
    uint64_t grad_share;
    float momentum;
    float grad_step;
    float velocity_step;
};

}  // namespace chrono_compute::optim

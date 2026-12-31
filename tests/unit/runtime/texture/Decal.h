// SPDX-License-Identifier: BSD-3-Clause

#pragma once

#include "chrono_compute/runtime/types/TextureView.h"

namespace texture_gradient_test {

struct Decal {
    chrono_compute::Texture2DView image;
    float gain;
};

}  // namespace texture_gradient_test

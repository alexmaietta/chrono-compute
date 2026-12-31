// SPDX-License-Identifier: BSD-3-Clause

#pragma once

#include "chrono_compute/runtime/types/Prelude.h"

namespace chrono_compute::image {

enum class Colormap : int32_t {
    Grayscale,
    Turbo,
    Viridis,
};

}  // namespace chrono_compute::image

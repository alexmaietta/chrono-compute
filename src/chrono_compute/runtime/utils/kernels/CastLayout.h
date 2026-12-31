// SPDX-License-Identifier: BSD-3-Clause

#pragma once

#include "chrono_compute/runtime/device/kernels/StridedCopy.h"
#include "chrono_compute/runtime/types/Prelude.h"

namespace chrono_compute {

static const int32_t cast_signed = 0;
static const int32_t cast_unsigned = 1;
static const int32_t cast_float = 2;
static const int32_t cast_bool = 3;
static const int32_t cast_bfloat16 = 4;

struct CastLayout {
    ElementLayout elements;
    int32_t scalar_size;
    int32_t scalar_kind;
};

}  // namespace chrono_compute

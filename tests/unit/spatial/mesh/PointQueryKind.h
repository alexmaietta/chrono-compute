// SPDX-License-Identifier: BSD-3-Clause

#pragma once

#include "chrono_compute/runtime/types/Prelude.h"

namespace chrono_compute {

enum class PointQueryKind : int32_t {
    NoSign,
    SignByRays,
    SignByNormal,
    SignByParity,
    SignByWindingNumber,
    FurthestNoSign,
};

}  // namespace chrono_compute

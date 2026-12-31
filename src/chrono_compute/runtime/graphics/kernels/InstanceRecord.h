// SPDX-License-Identifier: BSD-3-Clause

#pragma once

#include "chrono_compute/runtime/types/Vector.h"

namespace chrono_compute {

struct InstanceRecord {
    Vec4 transform[3];
    uint32_t custom_index_and_mask;
    uint32_t binding_offset_and_flags;
    uint64_t bottom_level;
};

}  // namespace chrono_compute

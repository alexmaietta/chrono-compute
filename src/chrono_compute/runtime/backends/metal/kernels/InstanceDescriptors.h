// SPDX-License-Identifier: BSD-3-Clause

#pragma once

#include "chrono_compute/runtime/types/Prelude.h"

namespace chrono_compute::metal {

struct InstanceRecord {
    float transform[12];
    uint32_t custom_index_and_mask;
    uint32_t table_offset_and_flags;
    uint64_t bottom_level;
};

struct InstanceDescriptor {
    float transform[12];
    uint32_t options;
    uint32_t mask;
    uint32_t table_offset;
    uint32_t custom_index;
    uint64_t bottom_level;
};

}  // namespace chrono_compute::metal

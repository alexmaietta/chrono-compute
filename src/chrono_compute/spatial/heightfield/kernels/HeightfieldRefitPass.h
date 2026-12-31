// SPDX-License-Identifier: BSD-3-Clause

#pragma once

#include "chrono_compute/runtime/types/Vector.h"

namespace chrono_compute {

static const int32_t refit_levels_per_pass = 4;
static const int32_t refit_block_length = 1 << refit_levels_per_pass;
static const int32_t refit_group_length = refit_block_length / 2;
static const int32_t refit_groups_per_row = 32768;

struct HeightfieldRefitPass {
    int32_t base_level;
    Vec2i blocks_per_item;
    int32_t item_count;
};

}  // namespace chrono_compute

// SPDX-License-Identifier: BSD-3-Clause

#pragma once

#include "chrono_compute/spatial/bvh/BvhData.h"

namespace chrono_compute {

static const int32_t bvh_most_axis_bits = 16;
static const int32_t bvh_extent_word_count = 8;
static const int32_t bvh_upper_word_offset = 3;
static const int32_t bvh_group_extent_word_count = 6;

}  // namespace chrono_compute

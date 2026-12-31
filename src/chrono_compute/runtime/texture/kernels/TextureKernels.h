// SPDX-License-Identifier: BSD-3-Clause

#pragma once

#include "chrono_compute/runtime/types/Prelude.h"

namespace chrono_compute {

struct MipExtent {
    int32_t width;
    int32_t height;
    int32_t depth;
};

static const uint32_t line_surfaces = 0;
static const uint32_t image_surfaces = 1;
static const uint32_t volume_surfaces = 2;
static const uint32_t face_surfaces = 3;

struct MipLevels {
    uint64_t source;
    uint64_t target;
    MipExtent source_extent;
    MipExtent target_extent;
    int32_t layer_count;
    uint32_t format;
};

struct MipSurfaces {
    MipLevels levels;
    uint32_t shape;
    int32_t target_level;
};

static const uint32_t bc1_blocks = 0;
static const uint32_t bc2_blocks = 1;
static const uint32_t bc3_blocks = 2;
static const uint32_t bc4_unorm_blocks = 3;
static const uint32_t bc4_snorm_blocks = 4;
static const uint32_t bc5_unorm_blocks = 5;
static const uint32_t bc5_snorm_blocks = 6;
static const uint32_t bc6h_ufloat_blocks = 7;
static const uint32_t bc6h_float_blocks = 8;
static const uint32_t bc7_blocks = 9;

struct BlockRegion {
    uint64_t blocks;
    uint64_t texels;
    int32_t width;
    int32_t height;
    int32_t offset[3];
    int32_t count[3];
    uint32_t encoding;
    uint32_t block_size;
    uint32_t format;
};

}  // namespace chrono_compute

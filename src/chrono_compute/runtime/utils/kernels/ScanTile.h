// SPDX-License-Identifier: BSD-3-Clause

#pragma once

#include "chrono_compute/runtime/types/Prelude.h"

namespace chrono_compute {

static const int32_t scan_block_size = 256;
static const int32_t scan_items_per_thread = 8;
static const int32_t scan_tile_size = scan_block_size * scan_items_per_thread;

}  // namespace chrono_compute

// SPDX-License-Identifier: BSD-3-Clause

#pragma once

#include "chrono_compute/runtime/types/DevicePointer.h"
#include "chrono_compute/runtime/types/Prelude.h"
#include "chrono_compute/runtime/utils/kernels/ItemLimit.h"
#include "chrono_compute/runtime/utils/kernels/SortKeyKind.h"

namespace chrono_compute {

static const int32_t sort_block_size = 256;
static const int32_t sort_tile_words = 4096;
static const int32_t sort_digit_bits = 8;
static const int32_t sort_digit_count = 1 << sort_digit_bits;
static const int32_t sort_histogram_group_limit = 128;

struct SortPairs {
    DevicePointer<uint32_t> keys;
    DevicePointer<uint32_t> values;
};

struct SortBits {
    SortKeyKind key_kind;
    int32_t begin;
    int32_t end;
};

struct SortHistogram {
    DevicePointer<uint32_t> keys;
    DevicePointer<uint32_t> digit_counts;
    ItemLimit items;
    int32_t group_count;
    SortBits bits;
};

struct SortPass {
    SortPairs source;
    SortPairs target;
    DevicePointer<uint32_t> digit_counts;
    DevicePointer<uint32_t> tile_digit_starts;
    ItemLimit items;
    int32_t tile_count;
    int32_t value_words;
    SortKeyKind key_kind;
    int32_t first_bit;
    int32_t bit_count;
};

}  // namespace chrono_compute

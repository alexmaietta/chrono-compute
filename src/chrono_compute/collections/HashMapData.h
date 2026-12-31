// SPDX-License-Identifier: BSD-3-Clause

#pragma once

#include "chrono_compute/runtime/types/DevicePointer.h"
#include "chrono_compute/runtime/types/Prelude.h"

namespace chrono_compute {

static const uint64_t hash_map_empty_key = 0xFFFFFFFFFFFFFFFFull;
static const uint64_t hash_map_erased_key = 0xFFFFFFFFFFFFFFFEull;

static const int32_t whole_key_word_count = 2;
static const int32_t split_key_word_count = 3;

struct HashMapData {
    DevicePointer<uint32_t> key_words;
    DevicePointer<int32_t> values;
    int32_t table_size;
    int32_t live_count;
    int32_t occupied_count;
    int32_t failed_count;
};

}  // namespace chrono_compute

// SPDX-License-Identifier: BSD-3-Clause

#pragma once

#include "chrono_compute/runtime/array/OverwriteRecord.h"

namespace chrono_compute {

struct ArrayComparison {
    ElementLayout values;
    uint64_t record;
    int32_t word_count;
    int32_t element_count;
    int32_t thread_count;
};

}  // namespace chrono_compute

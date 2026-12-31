// SPDX-License-Identifier: BSD-3-Clause

#pragma once

#include "chrono_compute/runtime/types/Prelude.h"
#include "chrono_compute/runtime/utils/kernels/SortKeyKind.h"

namespace chrono_compute {

struct ExtremeFormat {
    SortKeyKind key_kind;
    int32_t bit_count;
    int32_t seeks_largest;
};

struct ExtremeCandidate {
    uint64_t key;
    int32_t item;
    int32_t padding;
};

}  // namespace chrono_compute

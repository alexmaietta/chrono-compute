// SPDX-License-Identifier: BSD-3-Clause

#pragma once

#include "chrono_compute/runtime/types/Prelude.h"

namespace chrono_compute {

struct ConditionalPredicates {
    uint64_t condition;
    uint64_t enclosing_predicate;
    uint64_t predicates;
};

}  // namespace chrono_compute

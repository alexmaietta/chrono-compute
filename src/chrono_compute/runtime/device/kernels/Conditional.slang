// SPDX-License-Identifier: BSD-3-Clause

#include "chrono_compute/runtime/device/kernels/ConditionalPredicates.h"

[shader("compute")]
[numthreads(1, 1, 1)]
void WritePredicates(uniform ConditionalPredicates conditional)
{
    bool is_reached = *Ptr<uint>(conditional.enclosing_predicate) != 0;
    bool is_true = *Ptr<int>(conditional.condition) != 0;

    Ptr<uint> predicates = Ptr<uint>(conditional.predicates);
    predicates[0] = is_reached && is_true ? 1 : 0;
    predicates[1] = is_reached && !is_true ? 1 : 0;
}

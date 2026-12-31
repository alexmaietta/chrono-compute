// SPDX-License-Identifier: BSD-3-Clause

#pragma once

#include "chrono_compute/runtime/types/ElementLayout.h"

#ifdef __SLANG__
#include "chrono_compute/runtime/atomics/AtomicOperations.slang"
#endif

namespace chrono_compute {

static const int32_t watched_extent = -1;
static const int32_t watched_gradless_extent = -2;
static const int32_t no_overwritten_element = 0x7fffffff;
static const int32_t recorded_values_offset = 64;

struct OverwriteRecord {
    ElementLayout grads;
    int32_t first_overwritten;
};

#ifdef __SLANG__
void CompareWithRecord(Ptr<OverwriteRecord> record, int element, uint64_t value, int word_count)
{
    Ptr<uint> words = Ptr<uint>(value);
    Ptr<uint> recorded = Ptr<uint>(uint64_t(record) + uint64_t(recorded_values_offset)) +
                         int64_t(element) * word_count;

    bool is_overwritten = false;
    for (int word = 0; word < word_count; ++word)
        is_overwritten = is_overwritten || words[word] != recorded[word];

    if (is_overwritten)
        MinOperation.Apply(&record.first_overwritten, element);
}
#endif

}  // namespace chrono_compute

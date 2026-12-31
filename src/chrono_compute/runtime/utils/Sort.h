// SPDX-License-Identifier: BSD-3-Clause

#pragma once

#include <cstdint>
#include <optional>

#include "chrono_compute/runtime/array/AnyArray.h"
#include "chrono_compute/runtime/utils/ItemCount.h"

namespace chrono_compute::utils {

void RadixSortPairs(
    const AnyArray& keys,
    const AnyArray& values,
    const ItemCount& count,
    const Stream& stream,
    int32_t begin_bit = 0,
    std::optional<int32_t> end_bit = std::nullopt
);

void SegmentedSortPairs(
    const AnyArray& keys,
    const AnyArray& values,
    const ItemCount& count,
    const AnyArray& segment_start_indices,
    const Stream& stream,
    const std::optional<AnyArray>& segment_end_indices = std::nullopt
);

}  // namespace chrono_compute::utils

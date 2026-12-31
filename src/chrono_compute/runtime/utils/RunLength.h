// SPDX-License-Identifier: BSD-3-Clause

#pragma once

#include <cstdint>
#include <optional>

#include "chrono_compute/runtime/array/AnyArray.h"
#include "chrono_compute/runtime/utils/ItemCount.h"

namespace chrono_compute::utils {

void RunlengthEncode(
    const AnyArray& values,
    const AnyArray& run_values,
    const AnyArray& run_lengths,
    const AnyArray& run_count,
    const Stream& stream,
    const std::optional<ItemCount>& value_count = std::nullopt
);

int32_t RunlengthEncode(
    const AnyArray& values,
    const AnyArray& run_values,
    const AnyArray& run_lengths,
    const Stream& stream,
    const std::optional<ItemCount>& value_count = std::nullopt
);

void UniqueConsecutive(
    const AnyArray& values,
    const AnyArray& unique_values,
    const AnyArray& unique_count,
    const Stream& stream,
    const std::optional<ItemCount>& value_count = std::nullopt
);

int32_t UniqueConsecutive(
    const AnyArray& values,
    const AnyArray& unique_values,
    const Stream& stream,
    const std::optional<ItemCount>& value_count = std::nullopt
);

}  // namespace chrono_compute::utils

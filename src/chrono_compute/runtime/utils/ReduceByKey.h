// SPDX-License-Identifier: BSD-3-Clause

#pragma once

#include <cstdint>
#include <optional>

#include "chrono_compute/runtime/array/AnyArray.h"
#include "chrono_compute/runtime/utils/ItemCount.h"

namespace chrono_compute::utils {

enum class ReduceOperation { Add, Min, Max };

struct KeyedArrays {
    AnyArray keys;
    AnyArray values;
};

void ReduceByKey(
    const KeyedArrays& items,
    const KeyedArrays& reduced,
    const AnyArray& reduced_count,
    const Stream& stream,
    ReduceOperation operation = ReduceOperation::Add,
    const std::optional<ItemCount>& item_count = std::nullopt
);

int32_t ReduceByKey(
    const KeyedArrays& items,
    const KeyedArrays& reduced,
    const Stream& stream,
    ReduceOperation operation = ReduceOperation::Add,
    const std::optional<ItemCount>& item_count = std::nullopt
);

}  // namespace chrono_compute::utils

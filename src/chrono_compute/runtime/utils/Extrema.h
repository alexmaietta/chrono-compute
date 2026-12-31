// SPDX-License-Identifier: BSD-3-Clause

#pragma once

#include <cstdint>
#include <optional>

#include "chrono_compute/runtime/array/AnyArray.h"
#include "chrono_compute/runtime/utils/ItemCount.h"

namespace chrono_compute::utils {

void ArrayMin(
    const AnyArray& values,
    const AnyArray& out,
    const Stream& stream,
    const std::optional<ItemCount>& value_count = std::nullopt,
    std::optional<int32_t> axis = std::nullopt
);

AnyArray ArrayMin(
    const AnyArray& values,
    const Stream& stream,
    const std::optional<ItemCount>& value_count = std::nullopt,
    std::optional<int32_t> axis = std::nullopt
);

void ArrayMax(
    const AnyArray& values,
    const AnyArray& out,
    const Stream& stream,
    const std::optional<ItemCount>& value_count = std::nullopt,
    std::optional<int32_t> axis = std::nullopt
);

AnyArray ArrayMax(
    const AnyArray& values,
    const Stream& stream,
    const std::optional<ItemCount>& value_count = std::nullopt,
    std::optional<int32_t> axis = std::nullopt
);

void ArrayArgMin(
    const AnyArray& values,
    const AnyArray& out,
    const Stream& stream,
    const std::optional<ItemCount>& value_count = std::nullopt,
    std::optional<int32_t> axis = std::nullopt
);

AnyArray ArrayArgMin(
    const AnyArray& values,
    const Stream& stream,
    const std::optional<ItemCount>& value_count = std::nullopt,
    std::optional<int32_t> axis = std::nullopt
);

void ArrayArgMax(
    const AnyArray& values,
    const AnyArray& out,
    const Stream& stream,
    const std::optional<ItemCount>& value_count = std::nullopt,
    std::optional<int32_t> axis = std::nullopt
);

AnyArray ArrayArgMax(
    const AnyArray& values,
    const Stream& stream,
    const std::optional<ItemCount>& value_count = std::nullopt,
    std::optional<int32_t> axis = std::nullopt
);

}  // namespace chrono_compute::utils

// SPDX-License-Identifier: BSD-3-Clause

#pragma once

#include <cstdint>
#include <optional>

#include "chrono_compute/runtime/array/AnyArray.h"
#include "chrono_compute/runtime/utils/ItemCount.h"

namespace chrono_compute::utils {

void ArraySum(
    const AnyArray& values,
    const AnyArray& out,
    const Stream& stream,
    const std::optional<ItemCount>& value_count = std::nullopt,
    std::optional<int32_t> axis = std::nullopt
);

AnyArray ArraySum(
    const AnyArray& values,
    const Stream& stream,
    const std::optional<ItemCount>& value_count = std::nullopt,
    std::optional<int32_t> axis = std::nullopt
);

void ArrayInner(
    const AnyArray& a,
    const AnyArray& b,
    const AnyArray& out,
    const Stream& stream,
    const std::optional<ItemCount>& count = std::nullopt,
    std::optional<int32_t> axis = std::nullopt
);

AnyArray ArrayInner(
    const AnyArray& a,
    const AnyArray& b,
    const Stream& stream,
    const std::optional<ItemCount>& count = std::nullopt,
    std::optional<int32_t> axis = std::nullopt
);

}  // namespace chrono_compute::utils

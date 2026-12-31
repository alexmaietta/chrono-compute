// SPDX-License-Identifier: BSD-3-Clause

#pragma once

#include <cstdint>
#include <optional>

#include "chrono_compute/runtime/array/AnyArray.h"

namespace chrono_compute::utils {

void ArrayCast(
    const AnyArray& source,
    const AnyArray& target,
    const Stream& stream,
    std::optional<int32_t> count = std::nullopt
);

}  // namespace chrono_compute::utils

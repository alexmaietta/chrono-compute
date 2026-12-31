// SPDX-License-Identifier: BSD-3-Clause

#pragma once

#include <cstdint>
#include <optional>

#include "chrono_compute/runtime/array/AnyArray.h"
#include "chrono_compute/runtime/array/Array.h"

namespace chrono_compute {

struct GradientFlow {
    AnyArray target;
    AnyArray source;
    int32_t element_count;
    int32_t elements_per_item = 1;
    std::optional<Array<int32_t>> item_count = std::nullopt;
};

void AddGradient(const GradientFlow& flow, const Stream& stream);
void AddScaledGradient(const GradientFlow& flow, const AnyArray& factors, const Stream& stream);

}  // namespace chrono_compute

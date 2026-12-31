// SPDX-License-Identifier: BSD-3-Clause

#pragma once

#include <cstdint>
#include <functional>
#include <optional>
#include <vector>

#include "chrono_compute/runtime/array/AnyArray.h"
#include "chrono_compute/runtime/device/Stream.h"

namespace chrono_compute::autodiff {

using StepFunction = std::function<
    void(int32_t index, const std::vector<AnyArray>& current, const std::vector<AnyArray>& next)>;

struct CheckpointOptions {
    std::optional<int32_t> interval;
};

std::vector<AnyArray> RunCheckpointed(
    const StepFunction& step,
    const std::vector<AnyArray>& states,
    int32_t step_count,
    const Stream& stream,
    const CheckpointOptions& options = {}
);

}  // namespace chrono_compute::autodiff

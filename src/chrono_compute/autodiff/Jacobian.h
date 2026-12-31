// SPDX-License-Identifier: BSD-3-Clause

#pragma once

#include <cstddef>
#include <optional>
#include <vector>

#include "chrono_compute/autodiff/GradCheck.h"
#include "chrono_compute/runtime/array/AnyArray.h"
#include "chrono_compute/runtime/device/Stream.h"

namespace chrono_compute::autodiff {

struct JacobianBlock {
    size_t input;
    size_t output;
    AnyArray derivatives;
};

std::vector<JacobianBlock> Jacobian(
    const ArrayFunction& function,
    const std::vector<AnyArray>& inputs,
    const Stream& stream
);
std::vector<JacobianBlock> JacobianFd(
    const ArrayFunction& function,
    const std::vector<AnyArray>& inputs,
    const Stream& stream,
    std::optional<double> step = std::nullopt
);

}  // namespace chrono_compute::autodiff

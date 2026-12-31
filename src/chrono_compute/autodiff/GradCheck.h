// SPDX-License-Identifier: BSD-3-Clause

#pragma once

#include <functional>
#include <optional>
#include <vector>

#include "chrono_compute/runtime/array/AnyArray.h"
#include "chrono_compute/runtime/array/tape/Tape.h"
#include "chrono_compute/runtime/core/Error.h"
#include "chrono_compute/runtime/device/Stream.h"

namespace chrono_compute::autodiff {

class CHRONO_COMPUTE_EXCEPTION GradientError : public Error {
  public:
    using Error::Error;
};

struct GradCheckOptions {
    std::optional<double> step;
    double absolute_tolerance = 1e-3;
    double relative_tolerance = 1e-2;
};

using ArrayFunction = std::function<std::vector<AnyArray>(const std::vector<AnyArray>&)>;

void GradCheck(
    const ArrayFunction& function,
    const std::vector<AnyArray>& inputs,
    const Stream& stream,
    const GradCheckOptions& options = {}
);
void GradCheckTape(const Tape& tape, const GradCheckOptions& options = {});

}  // namespace chrono_compute::autodiff

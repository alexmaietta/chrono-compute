// SPDX-License-Identifier: BSD-3-Clause

#pragma once

#include <array>
#include <cstdint>
#include <vector>

#include "chrono_compute/autodiff/optim/kernels/Optimizers.h"
#include "chrono_compute/runtime/array/AnyArray.h"
#include "chrono_compute/runtime/backends/KernelCode.h"
#include "chrono_compute/runtime/device/Stream.h"

namespace chrono_compute::optim {

void RequireParameters(const std::vector<AnyArray>& parameters, const Stream& stream);
void RequireStep(
    const std::vector<AnyArray>& parameters,
    const std::vector<AnyArray>& grads,
    const Stream& stream
);

std::vector<AnyArray> ListGrads(const std::vector<AnyArray>& parameters);
std::vector<AnyArray> CreateZeroState(
    const std::vector<AnyArray>& parameters,
    const Stream& stream
);

ParameterUpdate DescribeUpdate(
    const AnyArray& parameters,
    const AnyArray& grads,
    const KernelCode& code
);
std::array<uint32_t, 3> CoverElements(const ParameterUpdate& update);

}  // namespace chrono_compute::optim

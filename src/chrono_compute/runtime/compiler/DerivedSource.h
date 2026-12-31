// SPDX-License-Identifier: BSD-3-Clause

#pragma once

#include <vector>

#include "chrono_compute/runtime/compiler/CompiledModule.h"
#include "chrono_compute/runtime/compiler/SlangCompiler.h"

namespace chrono_compute {

inline constexpr const char* backward_suffix = "Backward";
inline constexpr const char* deterministic_suffix = "Deterministic";

SlangSource MakeBackwardSource(
    const SlangSource& forward,
    const std::vector<CompiledKernel>& kernels
);
SlangSource MakeDeterministicSource(
    const SlangSource& original,
    const std::vector<CompiledKernel>& kernels
);
bool DependsOnThreadOrder(const CompiledKernel& kernel);

}  // namespace chrono_compute

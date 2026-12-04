// SPDX-License-Identifier: BSD-3-Clause
#pragma once

#include <vector>

#include "module.h"

namespace chrono_compute::device::kernel_compiler {

std::vector<KernelEntry> MergeEntries(const std::vector<CompiledCode>& codes);

} // namespace chrono_compute::device::kernel_compiler

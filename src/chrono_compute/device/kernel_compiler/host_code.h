// SPDX-License-Identifier: BSD-3-Clause
#pragma once

#include <cstddef>
#include <string>
#include <string_view>

#include "module.h"

namespace chrono_compute::device::kernel_compiler {

std::string FormatHostCode(const CompiledModule& compiled);

std::string FormatHostKernel(size_t index, const CompiledCode& code, std::string_view entry);

} // namespace chrono_compute::device::kernel_compiler

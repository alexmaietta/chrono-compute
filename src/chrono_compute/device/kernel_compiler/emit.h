// SPDX-License-Identifier: BSD-3-Clause
#pragma once

#include <string>

#include "compile.h"
#include "request.h"

namespace chrono_compute::device::kernel_compiler {

std::string FormatHeader(const Request& request, const CompiledModule& compiled);

std::string FormatSource(const Request& request, const CompiledModule& compiled);

std::string FormatHostCode(const CompiledModule& compiled);

std::string FormatDepfile(const Request& request, const CompiledModule& compiled);

} // namespace chrono_compute::device::kernel_compiler

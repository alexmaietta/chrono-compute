// SPDX-License-Identifier: BSD-3-Clause
#pragma once

#include "module.h"
#include "request.h"

namespace chrono_compute::device::kernel_compiler {

CompiledModule CompileModule(const Request& request);

} // namespace chrono_compute::device::kernel_compiler

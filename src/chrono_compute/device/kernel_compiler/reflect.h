// SPDX-License-Identifier: BSD-3-Clause
#pragma once

#include <vector>

#include <slang.h>

#include "module.h"

namespace chrono_compute::device::kernel_compiler {

std::vector<ReflectedEntry> ReflectEntries(slang::ProgramLayout& layout);

} // namespace chrono_compute::device::kernel_compiler

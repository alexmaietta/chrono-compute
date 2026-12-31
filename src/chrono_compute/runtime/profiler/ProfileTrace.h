// SPDX-License-Identifier: BSD-3-Clause

#pragma once

#include <string>
#include <vector>

#include "chrono_compute/runtime/profiler/Profiler.h"

namespace chrono_compute {

std::string FormatChromeTrace(const std::vector<ProfileFrame>& frames);

}  // namespace chrono_compute

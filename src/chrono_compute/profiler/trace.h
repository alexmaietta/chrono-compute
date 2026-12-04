// SPDX-License-Identifier: BSD-3-Clause
#pragma once

#include <string>
#include <vector>

#include "chrono_compute/profiler/frame.h"
#include "chrono_compute/profiler_export.h"

namespace chrono_compute::profiler {

CHRONO_COMPUTE_PROFILER_API std::string FormatTrace(const std::vector<Frame>& frames);

}

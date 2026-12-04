// SPDX-License-Identifier: BSD-3-Clause
#pragma once

#include <cstdint>
#include <vector>

#include "chrono_compute/util_export.h"

namespace chrono_compute::util {

CHRONO_COMPUTE_UTIL_API intptr_t CopyHandle(intptr_t handle);

CHRONO_COMPUTE_UTIL_API std::vector<intptr_t> CopyHandles(const std::vector<intptr_t>& handles);

CHRONO_COMPUTE_UTIL_API void ReleaseHandle(intptr_t handle);

CHRONO_COMPUTE_UTIL_API void ReleaseHandles(const std::vector<intptr_t>& handles);

} // namespace chrono_compute::util

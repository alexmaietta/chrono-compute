// SPDX-License-Identifier: BSD-3-Clause
#include "chrono_compute/util/version.h"

#include <fmt/format.h>

#include "build_info.h"

namespace chrono_compute::util {

std::string Version::ToString() const {
    if (patch != 0) {
        return fmt::format("{}.{}.{}", major, minor, patch);
    }
    return fmt::format("{}.{}", major, minor);
}

const BuildInfo& GetBuildInfo() {
    static const BuildInfo kBuildInfo{
        {CHRONO_COMPUTE_VERSION_MAJOR, CHRONO_COMPUTE_VERSION_MINOR, CHRONO_COMPUTE_VERSION_PATCH},
        CHRONO_COMPUTE_GIT_SHA,
        CHRONO_COMPUTE_GIT_DIRTY,
        CHRONO_COMPUTE_COMMIT_DATE,
        CHRONO_COMPUTE_BUILD_DATE,
        CHRONO_COMPUTE_VERSION_FULL};
    return kBuildInfo;
}

} // namespace chrono_compute::util

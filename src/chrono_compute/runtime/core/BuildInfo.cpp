// SPDX-License-Identifier: BSD-3-Clause

#include "chrono_compute/runtime/core/BuildInfo.h"

#include <tuple>

#include "build_info.h"

namespace chrono_compute {

std::string Version::ToString() const
{
    return std::to_string(major) + "." + std::to_string(minor) + "." + std::to_string(patch);
}

bool Version::operator==(const Version& other) const
{
    return std::tie(major, minor, patch) == std::tie(other.major, other.minor, other.patch);
}

bool Version::operator!=(const Version& other) const
{
    return !(*this == other);
}

const BuildInfo& GetBuildInfo()
{
    static const BuildInfo build_info{
        {CHRONO_COMPUTE_VERSION_MAJOR, CHRONO_COMPUTE_VERSION_MINOR, CHRONO_COMPUTE_VERSION_PATCH},
        CHRONO_COMPUTE_VERSION_FULL,
        CHRONO_COMPUTE_GIT_SHA,
        CHRONO_COMPUTE_GIT_MODIFIED,
        CHRONO_COMPUTE_COMMIT_DATE,
        CHRONO_COMPUTE_BUILD_DATE,
    };
    return build_info;
}

}  // namespace chrono_compute

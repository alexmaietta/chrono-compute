// SPDX-License-Identifier: BSD-3-Clause

#pragma once

#include <cstdint>
#include <string>
#include <string_view>

namespace chrono_compute {

struct Version {
    int32_t major = 0;
    int32_t minor = 0;
    int32_t patch = 0;

    std::string ToString() const;

    bool operator==(const Version& other) const;
    bool operator!=(const Version& other) const;
};

struct BuildInfo {
    Version version;
    std::string_view full_version;

    std::string_view commit;
    bool modified = false;
    std::string_view commit_date;

    std::string_view build_date;
};

const BuildInfo& GetBuildInfo();

}  // namespace chrono_compute

// SPDX-License-Identifier: BSD-3-Clause
#include <fmt/format.h>

#include "chrono_compute/util/environment.h"
#include "chrono_compute/util/error.h"
#include "chrono_compute/util/log.h"
#include "chrono_compute/util/retirement.h"
#include "chrono_compute/util/span.h"
#include "chrono_compute/util/text.h"
#include "chrono_compute/util/version.h"

using namespace chrono_compute;

int main() {
    const util::BuildInfo& build = util::GetBuildInfo();

    int released = 0;
    util::Retirement retirement;
    retirement.Retire([&] { ++released; });

    const int values[] = {1, 2, 3};
    const util::Span<const int> span(values);

    const bool right = !build.fullVersion.empty() && released == 1 && span.size() == 3 &&
                       util::FormatCount(2, "device") == "2 devices" &&
                       fmt::format("{} {}", "util", 2) == "util 2";
    fmt::print("chrono_compute {} {}\n", build.fullVersion, right ? "works" : "is WRONG");
    return right ? 0 : 1;
}

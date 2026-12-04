// SPDX-License-Identifier: BSD-3-Clause
#include "chrono_compute/device/execution/launch.h"

#include <limits>

#include <fmt/format.h>

#include "chrono_compute/device/memory/alignment.h"
#include "chrono_compute/util/error.h"

namespace chrono_compute::device {
namespace {

uint32_t CountAxis(uint64_t threads, uint32_t groupSize) {
    const uint64_t groups = DivideRoundingUp(threads, groupSize);
    if (groups > std::numeric_limits<uint32_t>::max()) {
        throw util::Error(fmt::format("{} threads in groups of {} need more than 2^32 groups on "
                                      "one axis",
                                      threads, groupSize));
    }
    return uint32_t(groups);
}

Groups CountThreadGroups(Size3 groupSize, const Threads& threads) {
    return {CountAxis(threads.x, groupSize.x), CountAxis(threads.y, groupSize.y),
            CountAxis(threads.z, groupSize.z)};
}

Groups CountThreadGroups(Size3, const Groups& groups) {
    return groups;
}

} // namespace

Groups CountGroups(Size3 groupSize, const Extent& extent) {
    return std::visit([&](const auto& sized) { return CountThreadGroups(groupSize, sized); },
                      extent);
}

} // namespace chrono_compute::device

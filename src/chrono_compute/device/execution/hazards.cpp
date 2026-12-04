// SPDX-License-Identifier: BSD-3-Clause
#include "chrono_compute/device/execution/hazards.h"

#include <algorithm>
#include <iterator>

namespace chrono_compute::device {

bool HazardTracker::Conflicts(util::Span<const Access> accesses) const {
    return std::any_of(accesses.begin(), accesses.end(),
                       [this](const Access& access) { return Conflicts(access); });
}

void HazardTracker::Add(util::Span<const Access> accesses) {
    for (const Access& access : accesses) {
        Touched& touched = m_touched[&access.resource.get()];
        ByteRanges& ranges = access.mode == AccessMode::Read ? touched.reads : touched.writes;
        ranges.Add(access.offset, access.offset + access.bytes);
    }
}

void HazardTracker::Clear() {
    m_touched.clear();
}

bool HazardTracker::Conflicts(const Access& access) const {
    const auto found = m_touched.find(&access.resource.get());
    if (found == m_touched.end()) {
        return false;
    }

    const uint64_t begin = access.offset;
    const uint64_t end = access.offset + access.bytes;
    const Touched& touched = found->second;
    const bool overwritten = touched.writes.Overlaps(begin, end);
    if (access.mode == AccessMode::Read) {
        return overwritten;
    }
    return overwritten || touched.reads.Overlaps(begin, end);
}

bool HazardTracker::ByteRanges::Overlaps(uint64_t begin, uint64_t end) const {
    const auto after = m_ends.lower_bound(end);
    if (after == m_ends.begin()) {
        return false;
    }
    return std::prev(after)->second > begin;
}

void HazardTracker::ByteRanges::Add(uint64_t begin, uint64_t end) {
    auto merged = m_ends.upper_bound(begin);
    if (merged != m_ends.begin() && std::prev(merged)->second >= begin) {
        merged = std::prev(merged);
    }

    while (merged != m_ends.end() && merged->first <= end) {
        begin = std::min(begin, merged->first);
        end = std::max(end, merged->second);
        merged = m_ends.erase(merged);
    }
    m_ends.emplace(begin, end);
}

} // namespace chrono_compute::device

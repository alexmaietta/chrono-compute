// SPDX-License-Identifier: BSD-3-Clause
#include "chrono_compute/device/execution/recording.h"

#include <algorithm>
#include <iterator>
#include <utility>

#include "chrono_compute/device/execution/sinks.h"
#include "chrono_compute/device/memory/buffer_access.h"

namespace chrono_compute::device {

void Recording::Record(Command command, util::Span<const ResourceAccess> accesses, Stages stages) {
    if (m_hazards.Conflicts(accesses)) {
        SeparatePhase();
    }
    m_hazards.Add(accesses);
    m_phaseStages |= stages;
    m_work.stages |= stages;
    m_work.commands.push_back(std::move(command));
}

void Recording::RecordCopy(const BufferRange& destination, const BufferRange& source) {
    const Location to = BufferAccess::Locate(destination);
    const Location from = BufferAccess::Locate(source);
    const uint64_t bytes = source.Bytes();
    const ResourceAccess accesses[] = {
        {from.allocation.get(), from.offset, bytes, AccessMode::Read},
        {to.allocation.get(), to.offset, bytes, AccessMode::Write}};
    Record(CopyCommand{to, from, bytes}, accesses, Stages::Transfer);
    Retain(BufferAccess::Storage(destination));
    Retain(BufferAccess::Storage(source));
}

void Recording::RecordFill(const BufferRange& destination, uint32_t value) {
    const Location to = BufferAccess::Locate(destination);
    const uint64_t bytes = destination.Bytes();
    const ResourceAccess access{to.allocation.get(), to.offset, bytes, AccessMode::Write};
    Record(FillCommand{to, bytes, value}, {&access, 1}, Stages::Transfer);
    Retain(BufferAccess::Storage(destination));
}

void Recording::CountCopiedBytes(uint64_t bytes) {
    m_work.copiedBytes += bytes;
}

void Recording::RecordGraph(const std::shared_ptr<const CapturedGraph>& graph) {
    Record(GraphCommand{*graph}, graph->accesses, graph->stages);
    Retain(graph);
    m_work.barriers += graph->barriers;
    m_work.copiedBytes += graph->copiedBytes;
}

void Recording::Follow(backends::TimelinePoint point) {
    m_work.waits.push_back(point);
}

void Recording::RunWhenComplete(std::function<void()> completion) {
    m_work.completions.push_back(std::move(completion));
}

bool Recording::Empty() const {
    return m_work.commands.empty() && m_work.waits.empty();
}

RecordedWork Recording::Finish() {
    ClosePhase();
    m_openBarrier.reset();
    m_phaseStages = Stages::None;
    m_hazards.Clear();
    m_retainedResources.clear();
    return std::exchange(m_work, {});
}

void Recording::SeparatePhase() {
    ClosePhase();
    m_openBarrier = m_work.commands.size();
    m_work.commands.emplace_back(BarrierCommand{m_phaseStages, Stages::None});
    m_phaseStages = Stages::None;
    m_hazards.Clear();
    ++m_work.barriers;
}

void Recording::ClosePhase() {
    if (m_openBarrier) {
        std::get<BarrierCommand>(m_work.commands[*m_openBarrier]).after = m_phaseStages;
    }
}

bool HazardTracker::Conflicts(util::Span<const ResourceAccess> accesses) const {
    return std::any_of(accesses.begin(), accesses.end(),
                       [this](const ResourceAccess& access) { return Conflicts(access); });
}

void HazardTracker::Add(util::Span<const ResourceAccess> accesses) {
    for (const ResourceAccess& access : accesses) {
        Touched& touched = m_touched[&access.resource.get()];
        ByteRanges& ranges = access.mode == AccessMode::Read ? touched.reads : touched.writes;
        ranges.Add(access.offset, access.offset + access.bytes);
    }
}

void HazardTracker::Clear() {
    m_touched.clear();
}

bool HazardTracker::Conflicts(const ResourceAccess& access) const {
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

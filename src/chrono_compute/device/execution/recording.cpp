// SPDX-License-Identifier: BSD-3-Clause
#include "chrono_compute/device/execution/recording.h"

#include <iterator>
#include <utility>

namespace chrono_compute::device {
namespace {

Access Touch(const Location& location, uint64_t bytes, AccessMode mode) {
    return {&location.allocation.get(), location.offset, bytes, mode};
}

} // namespace

Location Locate(const BufferRange& range) {
    const Buffer& buffer = range.GetBuffer();
    return {*buffer.Storage(), buffer.StorageOffset() + range.Offset()};
}

Recording::Recording(TrafficCounters& traffic) : m_traffic(traffic) {}

void Recording::Record(Command command, util::Span<const Access> accesses, Retained retained) {
    if (m_hazards.Conflicts(accesses)) {
        m_work.commands.push_back(BarrierCommand{});
        m_hazards.Clear();
        ++m_traffic.barriers;
    }
    m_hazards.Add(accesses);
    m_work.commands.push_back(std::move(command));
    m_work.retained.insert(m_work.retained.end(), std::make_move_iterator(retained.begin()),
                           std::make_move_iterator(retained.end()));
}

void Recording::RecordCopy(const BufferRange& destination, const BufferRange& source) {
    const Location to = Locate(destination);
    const Location from = Locate(source);
    const uint64_t bytes = source.Bytes();
    const Access accesses[] = {Touch(from, bytes, AccessMode::Read),
                               Touch(to, bytes, AccessMode::Write)};
    Record(CopyCommand{to, from, bytes}, accesses,
           {destination.GetBuffer().Storage(), source.GetBuffer().Storage()});
}

void Recording::RecordFill(const BufferRange& destination, uint32_t value) {
    const Location to = Locate(destination);
    const uint64_t bytes = destination.Bytes();
    const Access access = Touch(to, bytes, AccessMode::Write);
    Record(FillCommand{to, bytes, value}, {&access, 1}, {destination.GetBuffer().Storage()});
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
    m_hazards.Clear();
    return std::exchange(m_work, {});
}

} // namespace chrono_compute::device

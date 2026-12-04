// SPDX-License-Identifier: BSD-3-Clause
#include "chrono_compute/device/execution/recording.h"

#include <utility>

namespace chrono_compute::device {

Location Locate(const BufferRange& range) {
    const Buffer& buffer = range.GetBuffer();
    return {*buffer.Storage(), buffer.StorageOffset() + range.Offset()};
}

void Recording::Record(Command command, util::Span<const Access> accesses) {
    if (m_hazards.Conflicts(accesses)) {
        m_work.commands.push_back(BarrierCommand{});
        m_hazards.Clear();
        ++m_work.barriers;
    }
    m_hazards.Add(accesses);
    m_work.commands.push_back(std::move(command));
}

void Recording::RecordCopy(const BufferRange& destination, const BufferRange& source) {
    const Location to = Locate(destination);
    const Location from = Locate(source);
    const uint64_t bytes = source.Bytes();
    const Access accesses[] = {{from.allocation.get(), from.offset, bytes, AccessMode::Read},
                               {to.allocation.get(), to.offset, bytes, AccessMode::Write}};
    Record(CopyCommand{to, from, bytes}, accesses);
    Retain(destination.GetBuffer().Storage());
    Retain(source.GetBuffer().Storage());
}

void Recording::RecordFill(const BufferRange& destination, uint32_t value) {
    const Location to = Locate(destination);
    const uint64_t bytes = destination.Bytes();
    const Access access{to.allocation.get(), to.offset, bytes, AccessMode::Write};
    Record(FillCommand{to, bytes, value}, {&access, 1});
    Retain(destination.GetBuffer().Storage());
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
    m_retainedResources.clear();
    return std::exchange(m_work, {});
}

} // namespace chrono_compute::device

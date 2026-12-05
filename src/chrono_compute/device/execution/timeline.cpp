// SPDX-License-Identifier: BSD-3-Clause
#include "chrono_compute/device/execution/timeline.h"

#include <utility>

#include "chrono_compute/device/device.h"
#include "chrono_compute/util/error.h"

namespace chrono_compute::device {

Timeline::Timeline(Ref<Device> device, TimelineDesc desc)
    : m_device(std::move(device)), m_desc(desc) {}

Timeline::~Timeline() = default;

Device& Timeline::GetDevice() const {
    return *m_device;
}

uint64_t Timeline::Completed() const {
    util::ThrowUnimplemented("Timeline::Completed");
}

void Timeline::Wait(uint64_t) const {
    util::ThrowUnimplemented("Timeline::Wait");
}

ExportedTimeline Timeline::Export() const {
    util::ThrowUnimplemented("Timeline::Export");
}

} // namespace chrono_compute::device

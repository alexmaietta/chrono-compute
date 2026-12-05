// SPDX-License-Identifier: BSD-3-Clause
#pragma once

#include <cstdint>

#include "chrono_compute/device/interop.h"
#include "chrono_compute/device/ref.h"
#include "chrono_compute/device_export.h"

namespace chrono_compute::device {

class Device;

struct TimelineDesc {
    bool exportable = false;
};

class CHRONO_COMPUTE_DEVICE_API Timeline : public RefCounted {
  public:
    ~Timeline() override;

    Device& GetDevice() const;
    uint64_t Completed() const;
    void Wait(uint64_t value) const;
    ExportedTimeline Export() const;

  private:
    Timeline(Ref<Device> device, TimelineDesc desc);

    Ref<Device> m_device;
    TimelineDesc m_desc;
};

} // namespace chrono_compute::device

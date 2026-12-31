// SPDX-License-Identifier: BSD-3-Clause

#pragma once

#include <memory>

#include "chrono_compute/runtime/device/Device.h"

namespace chrono_compute {

struct EventState;

struct EventOptions {
    bool enable_timing = false;
};

class Event {
  public:
    explicit Event(const Device& device, EventOptions options = {});

    const Device& GetDevice() const;
    bool IsComplete() const;

    void Synchronize() const;

  private:
    friend class Stream;
    friend double GetEventElapsedTime(const Event& start, const Event& end);

    std::shared_ptr<EventState> m_state;
};

double GetEventElapsedTime(const Event& start, const Event& end);

}  // namespace chrono_compute

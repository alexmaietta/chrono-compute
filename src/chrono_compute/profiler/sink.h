// SPDX-License-Identifier: BSD-3-Clause
#pragma once

#include <memory>
#include <string_view>

#include "chrono_compute/profiler/zone.h"
#include "chrono_compute/profiler_export.h"

namespace chrono_compute::profiler {

class CHRONO_COMPUTE_PROFILER_API Sink {
  public:
    virtual ~Sink();

    virtual void Begin(ZoneId) {}

    virtual void End(ZoneId) {}

    virtual void Counter(ZoneId, double) {}

    virtual void Mark(ZoneId) {}

    virtual void NameThread(std::string_view) {}
};

CHRONO_COMPUTE_PROFILER_API void AddSink(std::shared_ptr<Sink> sink);

CHRONO_COMPUTE_PROFILER_API void RemoveSink(const std::shared_ptr<Sink>& sink);

} // namespace chrono_compute::profiler

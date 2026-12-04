// SPDX-License-Identifier: BSD-3-Clause
#include "../bindings.h"
#include "bindings.h"

namespace chrono_compute::python {

void BindProfiler(nb::module_& module) {
    BindProfilerZone(module);
    BindProfilerFrame(module);
    BindProfilerTrack(module);
    BindProfilerRecord(module);
    BindProfilerSink(module);
    BindProfilerReport(module);
    BindProfilerTrace(module);
}

} // namespace chrono_compute::python

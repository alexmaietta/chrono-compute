// SPDX-License-Identifier: BSD-3-Clause
#include "chrono_compute/profiler/track.h"

#include <nanobind/stl/string.h>
#include <nanobind/stl/string_view.h>
#include <nanobind/stl/vector.h>

#include "bindings.h"

namespace chrono_compute::python {

using namespace nb::literals;

void BindProfilerTrack(nb::module_& module) {
    nb::class_<profiler::Track>(module, "Track")
        .def(nb::init<>())
        .def_rw("name", &profiler::Track::name)
        .def_rw("gpu", &profiler::Track::gpu);

    module.def("get_tracks", &profiler::GetTracks);
    module.def("add_gpu_track", &profiler::AddGpuTrack, "name"_a);
    module.def("set_track_offset", &profiler::SetTrackOffset, "track"_a, "offset_ns"_a);
    module.def("add_zone", &profiler::AddZone, "frame"_a, "zone"_a,
               "domain"_a = profiler::Domain::Main());
}

} // namespace chrono_compute::python

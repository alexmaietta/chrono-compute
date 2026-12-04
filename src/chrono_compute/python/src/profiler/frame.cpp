// SPDX-License-Identifier: BSD-3-Clause
#include "chrono_compute/profiler/frame.h"

#include <optional>

#include <nanobind/stl/optional.h>
#include <nanobind/stl/vector.h>

#include "bindings.h"

namespace chrono_compute::python {

using namespace nb::literals;

void BindProfilerFrame(nb::module_& module) {
    nb::class_<profiler::Zone>(module, "Zone")
        .def(
            "__init__",
            [](profiler::Zone* zone, profiler::ZoneId id, uint32_t track, uint32_t depth,
               uint64_t startNs,
               uint64_t endNs) { new (zone) profiler::Zone{id, track, depth, startNs, endNs}; },
            "id"_a, "track"_a = 0, "depth"_a = 0, "start_ns"_a = 0, "end_ns"_a = 0)
        .def_rw("id", &profiler::Zone::id)
        .def_rw("track", &profiler::Zone::track)
        .def_rw("depth", &profiler::Zone::depth)
        .def_rw("start_ns", &profiler::Zone::startNs)
        .def_rw("end_ns", &profiler::Zone::endNs);

    nb::class_<profiler::Sample>(module, "Sample")
        .def(
            "__init__",
            [](profiler::Sample* sample, profiler::ZoneId id, uint32_t track, uint64_t timeNs,
               double value) { new (sample) profiler::Sample{id, track, timeNs, value}; },
            "id"_a, "track"_a = 0, "time_ns"_a = 0, "value"_a = 0.0)
        .def_rw("id", &profiler::Sample::id)
        .def_rw("track", &profiler::Sample::track)
        .def_rw("time_ns", &profiler::Sample::timeNs)
        .def_rw("value", &profiler::Sample::value);

    nb::class_<profiler::Marker>(module, "Marker")
        .def(
            "__init__",
            [](profiler::Marker* marker, profiler::ZoneId id, uint32_t track, uint64_t timeNs) {
                new (marker) profiler::Marker{id, track, timeNs};
            },
            "id"_a, "track"_a = 0, "time_ns"_a = 0)
        .def_rw("id", &profiler::Marker::id)
        .def_rw("track", &profiler::Marker::track)
        .def_rw("time_ns", &profiler::Marker::timeNs);

    nb::class_<profiler::Frame>(module, "Frame")
        .def(nb::init<>())
        .def_rw("index", &profiler::Frame::index)
        .def_rw("start_ns", &profiler::Frame::startNs)
        .def_rw("end_ns", &profiler::Frame::endNs)
        .def_rw("zones", &profiler::Frame::zones)
        .def_rw("samples", &profiler::Frame::samples)
        .def_rw("markers", &profiler::Frame::markers)
        .def_rw("domain", &profiler::Frame::domain);

    module.def(
        "begin_frame",
        [](std::optional<profiler::Domain> domain) {
            profiler::BeginFrame(domain.value_or(profiler::Domain::Current()));
        },
        "domain"_a = nb::none());
    module.def(
        "get_current_frame",
        [](std::optional<profiler::Domain> domain) {
            return profiler::GetCurrentFrame(domain.value_or(profiler::Domain::Current()));
        },
        "domain"_a = nb::none());
    module.def(
        "get_frames",
        [](std::optional<profiler::Domain> domain) {
            return profiler::GetFrames(domain.value_or(profiler::Domain::Current()));
        },
        "domain"_a = nb::none());
    module.def("get_all_frames", &profiler::GetAllFrames);
    module.def("set_history", &profiler::SetHistory, "frames"_a);
    module.def("clear", &profiler::Clear);
}

} // namespace chrono_compute::python

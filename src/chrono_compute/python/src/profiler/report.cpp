// SPDX-License-Identifier: BSD-3-Clause
#include "chrono_compute/profiler/report.h"

#include <nanobind/stl/string.h>
#include <nanobind/stl/vector.h>

#include "bindings.h"

namespace chrono_compute::python {

using namespace nb::literals;

void BindProfilerReport(nb::module_& module) {
    nb::class_<profiler::ReportNode>(module, "ReportNode")
        .def(nb::init<>())
        .def_rw("name", &profiler::ReportNode::name)
        .def_rw("ms", &profiler::ReportNode::ms)
        .def_rw("calls", &profiler::ReportNode::calls)
        .def_rw("percent", &profiler::ReportNode::percent)
        .def_rw("min_ms", &profiler::ReportNode::minMs)
        .def_rw("max_ms", &profiler::ReportNode::maxMs)
        .def_rw("children", &profiler::ReportNode::children);

    nb::class_<profiler::ReportTrack>(module, "ReportTrack")
        .def(nb::init<>())
        .def_rw("name", &profiler::ReportTrack::name)
        .def_rw("gpu", &profiler::ReportTrack::gpu)
        .def_rw("ms", &profiler::ReportTrack::ms)
        .def_rw("zones", &profiler::ReportTrack::zones);

    nb::class_<profiler::ReportCounter>(module, "ReportCounter")
        .def(nb::init<>())
        .def_rw("name", &profiler::ReportCounter::name)
        .def_rw("samples", &profiler::ReportCounter::samples)
        .def_rw("mean", &profiler::ReportCounter::mean)
        .def_rw("min", &profiler::ReportCounter::min)
        .def_rw("max", &profiler::ReportCounter::max)
        .def_rw("last", &profiler::ReportCounter::last);

    nb::class_<profiler::Report>(module, "Report")
        .def(nb::init<>())
        .def_rw("frames", &profiler::Report::frames)
        .def_rw("frame_ms", &profiler::Report::frameMs)
        .def_rw("tracks", &profiler::Report::tracks)
        .def_rw("counters", &profiler::Report::counters)
        .def_rw("markers", &profiler::Report::markers);

    nb::enum_<profiler::ZoneOrder>(module, "ZoneOrder")
        .value("RECORDED", profiler::ZoneOrder::Recorded)
        .value("SLOWEST", profiler::ZoneOrder::Slowest);

    nb::class_<profiler::ReportFilter>(module, "ReportFilter")
        .def(nb::init<>())
        .def_rw("depth", &profiler::ReportFilter::depth)
        .def_rw("min_ms", &profiler::ReportFilter::minMs)
        .def_rw("order", &profiler::ReportFilter::order);

    module.def("summarize", &profiler::Summarize, "frames"_a);
    module.def("format_report", &profiler::FormatReport, "report"_a,
               "filter"_a = profiler::ReportFilter());
    module.def("format_report_json", &profiler::FormatReportJson, "report"_a);
}

} // namespace chrono_compute::python

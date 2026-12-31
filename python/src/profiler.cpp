// SPDX-License-Identifier: BSD-3-Clause

#include <cstdint>
#include <functional>
#include <memory>
#include <optional>
#include <string>
#include <string_view>
#include <vector>

#include <nanobind/nanobind.h>
#include <nanobind/stl/optional.h>
#include <nanobind/stl/shared_ptr.h>
#include <nanobind/stl/string.h>
#include <nanobind/stl/string_view.h>
#include <nanobind/stl/vector.h>
#include <nanobind/trampoline.h>

#include "bindings.h"
#include "chrono_compute/runtime/profiler/Nvtx.h"
#include "chrono_compute/runtime/profiler/ProfileReport.h"
#include "chrono_compute/runtime/profiler/ProfileTrace.h"
#include "chrono_compute/runtime/profiler/ProfileZones.h"
#include "chrono_compute/runtime/profiler/Profiler.h"
#include "chrono_compute/runtime/profiler/Roctx.h"

namespace nb = nanobind;
using namespace nb::literals;

namespace chrono_compute::python {

namespace {

class PythonSink : public ProfileSink {
  public:
    NB_TRAMPOLINE(ProfileSink, 5);

    void BeginZone(const ProfileName& name) override
    {
        const nb::gil_scoped_acquire gil;
        NB_OVERRIDE_NAME("begin_zone", BeginZone, name);
    }

    void EndZone(const ProfileName& name) override
    {
        const nb::gil_scoped_acquire gil;
        NB_OVERRIDE_NAME("end_zone", EndZone, name);
    }

    void RecordCounter(const ProfileName& name, double value) override
    {
        const nb::gil_scoped_acquire gil;
        NB_OVERRIDE_NAME("record_counter", RecordCounter, name, value);
    }

    void RecordMark(const ProfileName& name) override
    {
        const nb::gil_scoped_acquire gil;
        NB_OVERRIDE_NAME("record_mark", RecordMark, name);
    }

    void NameThread(const std::string& name) override
    {
        const nb::gil_scoped_acquire gil;
        NB_OVERRIDE_NAME("name_thread", NameThread, name);
    }
};

struct ZoneScope {
    ProfileName name;
    std::optional<ScopedZone> scope;
};

void BindNames(nb::module_& module)
{
    nb::class_<ProfileName>(module, "ProfileName")
        .def(nb::init_implicit<std::string>(), "text"_a)
        .def_prop_ro("text", &ProfileName::GetText)
        .def(
            "__eq__",
            &ProfileName::operator==,
            nb::sig("def __eq__(self, other: object, /) -> bool")
        )
        .def(
            "__hash__",
            [](const ProfileName& name) { return std::hash<std::string>()(name.GetText()); }
        )
        .def("__repr__", [](const ProfileName& name) {
            return "ProfileName(" + name.GetText() + ")";
        });

    nb::class_<ProfileDomain>(module, "ProfileDomain")
        .def(nb::init<std::string_view>(), "name"_a)
        .def_static("main", &ProfileDomain::Main)
        .def_static("current", &ProfileDomain::Current)
        .def_static("set_current", &ProfileDomain::SetCurrent, "domain"_a)
        .def_prop_ro("name", &ProfileDomain::GetName)
        .def("begin_frame", &ProfileDomain::BeginFrame)
        .def_prop_ro("current_frame", &ProfileDomain::GetCurrentFrame)
        .def_prop_ro("frames", &ProfileDomain::GetFrames)
        .def("add_zone", &ProfileDomain::AddZone, "frame"_a, "zone"_a)
        .def(
            "__eq__",
            &ProfileDomain::operator==,
            nb::sig("def __eq__(self, other: object, /) -> bool")
        )
        .def("__repr__", [](const ProfileDomain& domain) {
            return "ProfileDomain(" + domain.GetName() + ")";
        });
}

void BindEvents(nb::module_& module)
{
    nb::class_<ProfileTrack>(module, "ProfileTrack")
        .def(
            "__init__",
            [](ProfileTrack* track, const std::string& name, bool is_gpu) {
                new (track) ProfileTrack{name, is_gpu};
            },
            "name"_a = "",
            "is_gpu"_a = false
        )
        .def_rw("name", &ProfileTrack::name)
        .def_rw("is_gpu", &ProfileTrack::is_gpu);

    nb::class_<ProfileZone>(module, "ProfileZone")
        .def(
            "__init__",
            [](ProfileZone* zone,
               const ProfileNameArgument& name,
               uint32_t track,
               uint32_t depth,
               uint64_t start_ns,
               uint64_t end_ns) { new (zone) ProfileZone{name, track, depth, start_ns, end_ns}; },
            "name"_a,
            "track"_a = 0,
            "depth"_a = 0,
            "start_ns"_a = 0,
            "end_ns"_a = 0
        )
        .def_prop_rw(
            "name",
            [](const ProfileZone& zone) { return zone.name; },
            [](ProfileZone& zone, const ProfileNameArgument& name) { zone.name = name; }
        )
        .def_rw("track", &ProfileZone::track)
        .def_rw("depth", &ProfileZone::depth)
        .def_rw("start_ns", &ProfileZone::start_ns)
        .def_rw("end_ns", &ProfileZone::end_ns);

    nb::class_<ProfileSample>(module, "ProfileSample")
        .def(
            "__init__",
            [](ProfileSample* sample,
               const ProfileNameArgument& name,
               uint32_t track,
               uint64_t time_ns,
               double value) { new (sample) ProfileSample{name, track, time_ns, value}; },
            "name"_a,
            "track"_a = 0,
            "time_ns"_a = 0,
            "value"_a = 0.0
        )
        .def_prop_rw(
            "name",
            [](const ProfileSample& sample) { return sample.name; },
            [](ProfileSample& sample, const ProfileNameArgument& name) { sample.name = name; }
        )
        .def_rw("track", &ProfileSample::track)
        .def_rw("time_ns", &ProfileSample::time_ns)
        .def_rw("value", &ProfileSample::value);

    nb::class_<ProfileMark>(module, "ProfileMark")
        .def(
            "__init__",
            [](
                ProfileMark* mark, const ProfileNameArgument& name, uint32_t track, uint64_t time_ns
            ) { new (mark) ProfileMark{name, track, time_ns}; },
            "name"_a,
            "track"_a = 0,
            "time_ns"_a = 0
        )
        .def_prop_rw(
            "name",
            [](const ProfileMark& mark) { return mark.name; },
            [](ProfileMark& mark, const ProfileNameArgument& name) { mark.name = name; }
        )
        .def_rw("track", &ProfileMark::track)
        .def_rw("time_ns", &ProfileMark::time_ns);

    nb::class_<ProfileFrame>(module, "ProfileFrame")
        .def(
            "__init__",
            [](ProfileFrame* frame,
               const ProfileDomain& domain,
               uint64_t index,
               uint64_t start_ns,
               uint64_t end_ns,
               const std::vector<ProfileZone>& zones,
               const std::vector<ProfileSample>& samples,
               const std::vector<ProfileMark>& marks) {
                new (frame) ProfileFrame{domain, index, start_ns, end_ns, zones, samples, marks};
            },
            "domain"_a,
            "index"_a = 0,
            "start_ns"_a = 0,
            "end_ns"_a = 0,
            "zones"_a = std::vector<ProfileZone>(),
            "samples"_a = std::vector<ProfileSample>(),
            "marks"_a = std::vector<ProfileMark>()
        )
        .def_rw("domain", &ProfileFrame::domain)
        .def_rw("index", &ProfileFrame::index)
        .def_rw("start_ns", &ProfileFrame::start_ns)
        .def_rw("end_ns", &ProfileFrame::end_ns)
        .def_rw("zones", &ProfileFrame::zones)
        .def_rw("samples", &ProfileFrame::samples)
        .def_rw("marks", &ProfileFrame::marks);
}

void BindRecording(nb::module_& module)
{
    nb::class_<ProfileSink, PythonSink>(module, "ProfileSink")
        .def(nb::init<>())
        .def("begin_zone", &ProfileSink::BeginZone, "name"_a)
        .def("end_zone", &ProfileSink::EndZone, "name"_a)
        .def("record_counter", &ProfileSink::RecordCounter, "name"_a, "value"_a)
        .def("record_mark", &ProfileSink::RecordMark, "name"_a)
        .def("name_thread", &ProfileSink::NameThread, "name"_a);

    module.attr("default_profile_history") = default_profile_history;

    module.def("set_profiling", &SetProfiling, "enabled"_a);
    module.def("is_profiling", &IsProfiling);
    module.def("set_kernel_zones", &SetKernelZones, "enabled"_a);
    module.def("has_kernel_zones", &HasKernelZones);
    module.def("get_profile_time", &GetProfileTime);
    module.def(
        "record_counter",
        [](const ProfileNameArgument& name, double value) { RecordCounter(name, value); },
        "name"_a,
        "value"_a
    );
    module.def("record_mark", [](const ProfileNameArgument& name) { RecordMark(name); }, "name"_a);
    module.def("set_thread_name", &SetThreadName, "name"_a);
    module.def("get_profile_frames", &GetProfileFrames);
    module.def("set_profile_history", &SetProfileHistory, "max_frames"_a);
    module.def("clear_profile", &ClearProfile);
    module.def("get_profile_tracks", &GetProfileTracks);
    module.def("add_gpu_track", &AddGpuTrack, "name"_a);
    module.def("add_profile_sink", &AddProfileSink, "sink"_a);
    module.def("remove_profile_sink", &RemoveProfileSink, "sink"_a);
    module.def("attach_nvtx", &AttachNvtx);
    module.def("attach_roctx", &AttachRoctx);

    nb::class_<ZoneScope>(module, "ScopedZone")
        .def(
            "__init__",
            [](ZoneScope* scope, const ProfileNameArgument& name) {
                new (scope) ZoneScope{name, {}};
            },
            "name"_a
        )
        .def_prop_ro("name", [](const ZoneScope& scope) { return scope.name; })
        .def(
            "__enter__",
            [](ZoneScope& scope) -> ZoneScope& {
                scope.scope.emplace(scope.name);
                return scope;
            },
            nb::rv_policy::reference
        )
        .def(
            "__exit__",
            [](ZoneScope& scope, nb::handle, nb::handle, nb::handle) { scope.scope.reset(); },
            "exc_type"_a.none(),
            "exc_value"_a.none(),
            "traceback"_a.none()
        );
}

void BindReports(nb::module_& module)
{
    nb::class_<ReportZone>(module, "ReportZone")
        .def(nb::init<>())
        .def_rw("name", &ReportZone::name)
        .def_rw("ms", &ReportZone::ms)
        .def_rw("calls", &ReportZone::calls)
        .def_rw("percent", &ReportZone::percent)
        .def_rw("min_ms", &ReportZone::min_ms)
        .def_rw("max_ms", &ReportZone::max_ms)
        .def_rw("children", &ReportZone::children);

    nb::class_<ReportTrack>(module, "ReportTrack")
        .def(nb::init<>())
        .def_rw("name", &ReportTrack::name)
        .def_rw("is_gpu", &ReportTrack::is_gpu)
        .def_rw("ms", &ReportTrack::ms)
        .def_rw("zones", &ReportTrack::zones);

    nb::class_<ReportCounter>(module, "ReportCounter")
        .def(nb::init<>())
        .def_rw("name", &ReportCounter::name)
        .def_rw("samples", &ReportCounter::samples)
        .def_rw("mean", &ReportCounter::mean)
        .def_rw("min", &ReportCounter::min)
        .def_rw("max", &ReportCounter::max)
        .def_rw("last", &ReportCounter::last);

    nb::enum_<ReportOrder>(module, "ReportOrder")
        .value("RECORDED", ReportOrder::Recorded)
        .value("SLOWEST", ReportOrder::Slowest);

    nb::class_<ReportFilter>(module, "ReportFilter")
        .def(
            "__init__",
            [](ReportFilter* filter, int max_depth, double min_ms, ReportOrder order) {
                new (filter) ReportFilter{max_depth, min_ms, order};
            },
            "max_depth"_a = ReportFilter().max_depth,
            "min_ms"_a = ReportFilter().min_ms,
            "order"_a = ReportFilter().order
        )
        .def_rw("max_depth", &ReportFilter::max_depth)
        .def_rw("min_ms", &ReportFilter::min_ms)
        .def_rw("order", &ReportFilter::order);

    nb::class_<ProfileReport>(module, "ProfileReport")
        .def(nb::init<>())
        .def_static("summarize", &ProfileReport::Summarize, "frames"_a)
        .def("format_text", &ProfileReport::FormatText, "filter"_a = ReportFilter())
        .def("format_json", &ProfileReport::FormatJson)
        .def_rw("frames", &ProfileReport::frames)
        .def_rw("frame_ms", &ProfileReport::frame_ms)
        .def_rw("marks", &ProfileReport::marks)
        .def_rw("tracks", &ProfileReport::tracks)
        .def_rw("counters", &ProfileReport::counters);

    module.def("format_chrome_trace", &FormatChromeTrace, "frames"_a);
}

}  // namespace

void BindProfiler(nb::module_& module)
{
    BindNames(module);
    BindEvents(module);
    BindRecording(module);
    BindReports(module);
}

}  // namespace chrono_compute::python

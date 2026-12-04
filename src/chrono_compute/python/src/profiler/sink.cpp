// SPDX-License-Identifier: BSD-3-Clause
#include "chrono_compute/profiler/sink.h"

#include <algorithm>
#include <memory>
#include <mutex>
#include <string_view>
#include <utility>
#include <vector>

#include <nanobind/stl/shared_ptr.h>
#include <nanobind/stl/string_view.h>
#include <nanobind/trampoline.h>

#include "bindings.h"

namespace chrono_compute::python {
namespace {

using namespace nb::literals;

class PythonSink : public profiler::Sink {
  public:
    NB_TRAMPOLINE(profiler::Sink, 5);

    void Begin(profiler::ZoneId zone) override {
        Forward([&] { NB_OVERRIDE_NAME("begin", Begin, zone); });
    }

    void End(profiler::ZoneId zone) override {
        Forward([&] { NB_OVERRIDE_NAME("end", End, zone); });
    }

    void Counter(profiler::ZoneId zone, double value) override {
        Forward([&] { NB_OVERRIDE_NAME("counter", Counter, zone, value); });
    }

    void Mark(profiler::ZoneId zone) override {
        Forward([&] { NB_OVERRIDE_NAME("mark", Mark, zone); });
    }

    void NameThread(std::string_view name) override {
        Forward([&] { NB_OVERRIDE_NAME("name_thread", NameThread, name); });
    }

  private:
    template <class Call> void Forward(const Call& call) {
        if (!Py_IsInitialized()) {
            return;
        }
        nb::gil_scoped_acquire gil;
        try {
            call();
        } catch (nb::python_error& error) {
            error.discard_as_unraisable("chrono_compute profiler sink");
        }
    }
};

struct PythonSinks {
    std::mutex mutex;
    std::vector<std::shared_ptr<profiler::Sink>> sinks;
};

PythonSinks& GetPythonSinks() {
    static PythonSinks& sinks = *new PythonSinks();
    return sinks;
}

void AddPythonSink(std::shared_ptr<profiler::Sink> sink) {
    PythonSinks& python = GetPythonSinks();
    {
        const std::lock_guard<std::mutex> lock(python.mutex);
        python.sinks.push_back(sink);
    }
    profiler::AddSink(std::move(sink));
}

void RemovePythonSink(const std::shared_ptr<profiler::Sink>& sink) {
    PythonSinks& python = GetPythonSinks();
    {
        const std::lock_guard<std::mutex> lock(python.mutex);
        python.sinks.erase(std::remove(python.sinks.begin(), python.sinks.end(), sink),
                           python.sinks.end());
    }
    profiler::RemoveSink(sink);
}

void RemoveEveryPythonSink() {
    std::vector<std::shared_ptr<profiler::Sink>> removed;
    {
        PythonSinks& python = GetPythonSinks();
        const std::lock_guard<std::mutex> lock(python.mutex);
        removed.swap(python.sinks);
    }
    for (const std::shared_ptr<profiler::Sink>& sink : removed) {
        profiler::RemoveSink(sink);
    }
}

} // namespace

void BindProfilerSink(nb::module_& module) {
    nb::class_<profiler::Sink, PythonSink>(module, "Sink")
        .def(nb::init<>())
        .def(
            "begin", [](profiler::Sink& sink, profiler::ZoneId zone) { sink.Sink::Begin(zone); },
            "zone"_a)
        .def(
            "end", [](profiler::Sink& sink, profiler::ZoneId zone) { sink.Sink::End(zone); },
            "zone"_a)
        .def(
            "counter",
            [](profiler::Sink& sink, profiler::ZoneId zone, double value) {
                sink.Sink::Counter(zone, value);
            },
            "zone"_a, "value"_a)
        .def(
            "mark", [](profiler::Sink& sink, profiler::ZoneId zone) { sink.Sink::Mark(zone); },
            "zone"_a)
        .def(
            "name_thread",
            [](profiler::Sink& sink, std::string_view name) { sink.Sink::NameThread(name); },
            "name"_a);

    module.def("add_sink", &AddPythonSink, "sink"_a);
    module.def("remove_sink", &RemovePythonSink, "sink"_a);
    nb::module_::import_("atexit").attr("register")(nb::cpp_function(&RemoveEveryPythonSink));
}

} // namespace chrono_compute::python

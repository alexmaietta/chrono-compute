// SPDX-License-Identifier: BSD-3-Clause
#include "chrono_compute/util/log.h"

#include <memory>
#include <string_view>
#include <utility>

#include <nanobind/stl/function.h>
#include <nanobind/stl/string_view.h>

#include "bindings.h"

namespace chrono_compute::python {
namespace {

using namespace nb::literals;

class PythonCallable {
  public:
    explicit PythonCallable(nb::object callable) : m_callable(callable.release().ptr()) {}

    PythonCallable(const PythonCallable&) = delete;
    PythonCallable& operator=(const PythonCallable&) = delete;

    ~PythonCallable() {
        if (!Py_IsInitialized()) {
            return;
        }
        nb::gil_scoped_acquire gil;
        Py_DECREF(m_callable);
    }

    nb::handle Get() const {
        return m_callable;
    }

  private:
    PyObject* m_callable;
};

util::LogSink MakeLogSink(nb::object callable) {
    if (callable.is_none()) {
        return nullptr;
    }
    if (!PyCallable_Check(callable.ptr())) {
        throw nb::type_error("the log sink must be callable or None");
    }

    auto owner = std::make_shared<PythonCallable>(std::move(callable));
    return [owner](util::LogLevel level, std::string_view message) {
        if (!Py_IsInitialized()) {
            return;
        }
        nb::gil_scoped_acquire gil;
        try {
            owner->Get()(level, message);
        } catch (nb::python_error& error) {
            error.discard_as_unraisable("chrono_compute log sink");
        }
    };
}

void SetPythonLogSink(nb::object callable) {
    util::LogSink sink = MakeLogSink(std::move(callable));
    nb::gil_scoped_release release;
    util::SetLogSink(std::move(sink));
}

} // namespace

void BindUtilLog(nb::module_& module) {
    nb::enum_<util::LogLevel>(module, "LogLevel")
        .value("DEBUG", util::LogLevel::Debug)
        .value("INFO", util::LogLevel::Info)
        .value("WARNING", util::LogLevel::Warning)
        .value("ERROR", util::LogLevel::Error)
        .value("OFF", util::LogLevel::Off);

    nb::enum_<util::LogColor>(module, "LogColor")
        .value("AUTO", util::LogColor::Auto)
        .value("ALWAYS", util::LogColor::Always)
        .value("NEVER", util::LogColor::Never);

    module.def("get_log_color", &util::GetLogColor);
    module.def("set_log_color", &util::SetLogColor, "color"_a);
    module.def("get_log_level", &util::GetLogLevel);
    module.def("set_log_level", &util::SetLogLevel, "level"_a);
    module.def("set_log_sink", &SetPythonLogSink, "sink"_a.none(),
               nb::sig("def set_log_sink(sink: collections.abc.Callable[[LogLevel, str], None] | "
                       "None) -> None"));
    module.def("log", &util::Log, "level"_a, "message"_a, nb::call_guard<nb::gil_scoped_release>());
    module.def("run_logging_exceptions", &util::RunLoggingExceptions, "task"_a, "run"_a,
               nb::call_guard<nb::gil_scoped_release>());

    nb::module_::import_("atexit").attr("register")(nb::cpp_function([] {
        nb::gil_scoped_release release;
        util::SetLogSink(nullptr);
    }));
}

} // namespace chrono_compute::python

// SPDX-License-Identifier: BSD-3-Clause

#include <memory>
#include <string>
#include <utility>

#include <nanobind/nanobind.h>
#include <nanobind/stl/shared_ptr.h>
#include <nanobind/stl/string.h>
#include <nanobind/stl/string_view.h>
#include <nanobind/trampoline.h>

#include "bindings.h"
#include "chrono_compute/runtime/core/BuildInfo.h"
#include "chrono_compute/runtime/core/Error.h"
#include "chrono_compute/runtime/core/Logger.h"

namespace nb = nanobind;
using namespace nb::literals;

namespace chrono_compute::python {

namespace {

class PythonLogger : public Logger {
  public:
    NB_TRAMPOLINE(Logger, 4);

    void Debug(const std::string& message) override
    {
        const nb::gil_scoped_acquire gil;
        NB_OVERRIDE_PURE_NAME("debug", Debug, message);
    }

    void Info(const std::string& message) override
    {
        const nb::gil_scoped_acquire gil;
        NB_OVERRIDE_PURE_NAME("info", Info, message);
    }

    void Warning(const std::string& message) override
    {
        const nb::gil_scoped_acquire gil;
        NB_OVERRIDE_PURE_NAME("warning", Warning, message);
    }

    void Error(const std::string& message) override
    {
        const nb::gil_scoped_acquire gil;
        NB_OVERRIDE_PURE_NAME("error", Error, message);
    }
};

void BindErrors(nb::module_& module)
{
    nb::exception<Error> error(module, "Error", PyExc_RuntimeError);
    nb::exception<ArgumentError>(module, "ArgumentError", error);
    nb::exception<IndexError>(module, "IndexError", error);
    nb::exception<UnsupportedError>(module, "UnsupportedError", error);
    nb::exception<DriverError> driver_error(module, "DriverError", error);
    nb::exception<DeviceLostError>(module, "DeviceLostError", driver_error);
    nb::exception<OutOfMemoryError>(module, "OutOfMemoryError", driver_error);
}

void BindBuildInfo(nb::module_& module)
{
    nb::class_<Version>(module, "Version")
        .def_ro("major", &Version::major)
        .def_ro("minor", &Version::minor)
        .def_ro("patch", &Version::patch)
        .def("__eq__", &Version::operator==, nb::sig("def __eq__(self, other: object, /) -> bool"))
        .def("__str__", &Version::ToString)
        .def("__repr__", [](const Version& version) {
            return "Version(" + version.ToString() + ")";
        });

    nb::class_<BuildInfo>(module, "BuildInfo")
        .def_ro("version", &BuildInfo::version)
        .def_ro("full_version", &BuildInfo::full_version)
        .def_ro("commit", &BuildInfo::commit)
        .def_ro("modified", &BuildInfo::modified)
        .def_ro("commit_date", &BuildInfo::commit_date)
        .def_ro("build_date", &BuildInfo::build_date);

    module.def("get_build_info", &GetBuildInfo, nb::rv_policy::reference);
}

void BindLogger(nb::module_& module)
{
    nb::enum_<LogLevel> level(module, "LogLevel");
    level.value("DEBUG", LogLevel::Debug)
        .value("INFO", LogLevel::Info)
        .value("WARNING", LogLevel::Warning)
        .value("ERROR", LogLevel::Error);

    module.attr("LOG_DEBUG") = level.attr("DEBUG");
    module.attr("LOG_INFO") = level.attr("INFO");
    module.attr("LOG_WARNING") = level.attr("WARNING");
    module.attr("LOG_ERROR") = level.attr("ERROR");

    nb::class_<Logger, PythonLogger>(module, "Logger")
        .def(nb::init<>())
        .def("debug", &Logger::Debug, "message"_a)
        .def("info", &Logger::Info, "message"_a)
        .def("warning", &Logger::Warning, "message"_a)
        .def("error", &Logger::Error, "message"_a);

    module.def("get_logger", &GetLogger);
    module.def(
        "set_logger",
        &SetLogger,
        "logger"_a.none(),
        nb::sig("def set_logger(logger: Logger | None) -> None")
    );
    module.def("get_log_level", &GetLogLevel);
    module.def("set_log_level", &SetLogLevel, "level"_a);

    nb::module_::import_("atexit").attr("register")(nb::cpp_function([]() { SetLogger(nullptr); }));
}

}  // namespace

void BindCore(nb::module_& module)
{
    BindErrors(module);
    BindBuildInfo(module);
    BindLogger(module);
}

}  // namespace chrono_compute::python

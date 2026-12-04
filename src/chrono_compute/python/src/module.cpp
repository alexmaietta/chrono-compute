// SPDX-License-Identifier: BSD-3-Clause
#include <string>

#include <fmt/format.h>
#include <nanobind/nanobind.h>

#include "bindings.h"
#include "chrono_compute/util/version.h"

namespace chrono_compute::python {
namespace {

struct Submodule {
    const char* name;
    void (*bind)(nb::module_& module);
};

constexpr Submodule kSubmodules[] = {
    {"util", BindUtil},
    {"profiler", BindProfiler},
    {"device", BindDevice},
    {"tensor", BindTensor},
};

void RequireMatchingLibraries() {
    const std::string_view loaded = util::GetBuildInfo().fullVersion;
    if (loaded != CHRONO_COMPUTE_PYTHON_VERSION) {
        throw nb::import_error(fmt::format("chrono_compute {} loaded chrono_compute libraries {}, "
                                           "reinstall chrono-compute and chrono-compute-libs at "
                                           "the same version",
                                           CHRONO_COMPUTE_PYTHON_VERSION, loaded)
                                   .c_str());
    }
}

void AddSubmodule(nb::module_& parent, const Submodule& submodule) {
    const std::string fullName = fmt::format("chrono_compute.{}", submodule.name);
    nb::module_ module = nb::steal<nb::module_>(PyModule_New(fullName.c_str()));
    if (!module.is_valid()) {
        throw nb::python_error();
    }

    submodule.bind(module);
    parent.attr(submodule.name) = module;
}

} // namespace
} // namespace chrono_compute::python

NB_MODULE(_chrono_compute, module) {
    using namespace chrono_compute::python;

    RequireMatchingLibraries();
    for (const Submodule& submodule : kSubmodules) {
        AddSubmodule(module, submodule);
    }
}

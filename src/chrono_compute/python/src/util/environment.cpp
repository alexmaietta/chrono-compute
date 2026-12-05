// SPDX-License-Identifier: BSD-3-Clause
#include "chrono_compute/util/environment.h"

#include <map>
#include <string>
#include <vector>

#include <nanobind/stl/map.h>
#include <nanobind/stl/optional.h>
#include <nanobind/stl/string.h>
#include <nanobind/stl/string_view.h>
#include <nanobind/stl/vector.h>

#include "bindings.h"

namespace chrono_compute::python {

using namespace nb::literals;

void BindUtilEnvironment(nb::module_& module) {
    module.def("read_environment_variable", &util::ReadEnvironmentVariable, "name"_a);
    module.def(
        "read_environment_choice",
        [](const char* name, const std::map<std::string, nb::object>& choices) {
            std::vector<util::Choice<nb::object>> options;
            options.reserve(choices.size());
            for (const auto& [choice, value] : choices) {
                options.push_back({choice, value});
            }
            return util::ReadEnvironmentChoice(name, options);
        },
        "name"_a, "choices"_a);
    module.def("throw_unknown_choice", &util::ThrowUnknownChoice, "name"_a, "value"_a, "names"_a);
}

} // namespace chrono_compute::python

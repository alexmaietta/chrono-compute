// SPDX-License-Identifier: BSD-3-Clause
#include "chrono_compute/util/text.h"

#include <string_view>

#include <nanobind/stl/pair.h>
#include <nanobind/stl/string.h>
#include <nanobind/stl/string_view.h>
#include <nanobind/stl/vector.h>

#include "bindings.h"

namespace chrono_compute::python {

using namespace nb::literals;

void BindUtilText(nb::module_& module) {
    module.def("format_count", &util::FormatCount, "count"_a, "noun"_a);
    module.def("lowercase", &util::Lowercase, "text"_a);
    module.def("join", &util::Join, "parts"_a, "separator"_a = ", ");
    module.def("split", &util::Split, "text"_a, "separator"_a);
    module.def("split_last", &util::SplitLast, "text"_a, "separator"_a);
    module.def("is_identifier", &util::IsIdentifier, "text"_a);
    module.def("digest", &util::Digest, "bytes"_a);
    module.def(
        "digest",
        [](const nb::bytes& bytes) {
            return util::Digest(std::string_view(bytes.c_str(), bytes.size()));
        },
        "bytes"_a);
}

} // namespace chrono_compute::python

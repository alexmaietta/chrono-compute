// SPDX-License-Identifier: BSD-3-Clause
#include "chrono_compute/util/message.h"

#include <cstddef>
#include <vector>

#include <nanobind/stl/vector.h>

#include "bindings.h"

namespace chrono_compute::python {

using namespace nb::literals;

void BindUtilMessage(nb::module_& module) {
    nb::class_<util::Message>(module, "Message")
        .def(nb::init<>())
        .def(
            "__init__",
            [](util::Message* message, const nb::bytes& bytes) {
                const auto* first = static_cast<const std::byte*>(bytes.data());
                new (message) util::Message(std::vector<std::byte>(first, first + bytes.size()));
            },
            "bytes"_a)
        .def_prop_ro("bytes",
                     [](const util::Message& message) {
                         const util::Span<const std::byte> bytes = message.Bytes();
                         return nb::bytes(bytes.data(), bytes.size());
                     })
        .def_prop_ro("handles", &util::Message::Handles)
        .def("attach", &util::Message::Attach, "handles"_a, nb::rv_policy::reference_internal)
        .def("adopt", &util::Message::Adopt, "handles"_a, nb::rv_policy::reference_internal);
}

} // namespace chrono_compute::python

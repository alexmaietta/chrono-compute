// SPDX-License-Identifier: BSD-3-Clause
#include "chrono_compute/util/handle.h"

#include <nanobind/stl/vector.h>

#include "bindings.h"

namespace chrono_compute::python {

using namespace nb::literals;

void BindUtilHandle(nb::module_& module) {
    module.def("copy_handle", &util::CopyHandle, "handle"_a);
    module.def("copy_handles", &util::CopyHandles, "handles"_a);
    module.def("release_handle", &util::ReleaseHandle, "handle"_a);
    module.def("release_handles", &util::ReleaseHandles, "handles"_a);
}

} // namespace chrono_compute::python

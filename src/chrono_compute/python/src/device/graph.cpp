// SPDX-License-Identifier: BSD-3-Clause
#include "chrono_compute/device/execution/graph.h"

#include "bindings.h"
#include "chrono_compute/device/device.h"
#include "chrono_compute/nanobind/casters.h"

namespace chrono_compute::python {

using namespace nb::literals;

void BindDeviceGraph(nb::module_& module) {
    nb::class_<device::Graph>(module, "Graph")
        .def("get_device",
             [](const device::Graph& graph) {
                 return device::Ref<device::Device>(&graph.GetDevice());
             })
        .def(
            "update",
            [](device::Graph& graph, const device::EntryPointInfo& entry,
               util::Span<const std::byte> params,
               size_t index) { graph.Update(entry, params, index); },
            "entry"_a, "params"_a, "index"_a = 0);
}

} // namespace chrono_compute::python

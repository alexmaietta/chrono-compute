// SPDX-License-Identifier: BSD-3-Clause
#include "chrono_compute/tensor/copy.h"

#include "../device/bindings.h"
#include "bindings.h"
#include "chrono_compute/nanobind/casters.h"

namespace chrono_compute::python {

using namespace nb::literals;

namespace {

using device::CommandQueue;
using tensor::Tensor;
using Bytes = util::Span<const std::byte>;
using Memory = util::Span<std::byte>;
using QueuedBytes = device::Operation (*)(CommandQueue&, const Tensor&, Bytes);
using CurrentBytes = device::Operation (*)(const Tensor&, Bytes);

nb::bytes ReadBytes(const Tensor& source) {
    const device::Download download = tensor::ReadAsync(source);
    const Bytes bytes = download.Bytes();
    return nb::bytes(bytes.data(), bytes.size());
}

} // namespace

void BindTensorCopy(nb::module_& module) {
    const auto keepQueue = nb::call_policy<KeepQueueAlive>();

    module.def("write", static_cast<QueuedBytes>(&tensor::Write), "queue"_a, "destination"_a,
               "data"_a, keepQueue);
    module.def("write", static_cast<CurrentBytes>(&tensor::Write), "destination"_a, "data"_a,
               keepQueue);
    module.def("read_async", nb::overload_cast<CommandQueue&, const Tensor&>(&tensor::ReadAsync),
               "queue"_a, "source"_a, keepQueue);
    module.def("read_async", nb::overload_cast<const Tensor&>(&tensor::ReadAsync), "source"_a,
               keepQueue);
    module.def("read_async",
               nb::overload_cast<CommandQueue&, const Tensor&, Memory>(&tensor::ReadAsync),
               "queue"_a, "source"_a, "destination"_a, keepQueue, nb::keep_alive<0, 3>());
    module.def("read_async", nb::overload_cast<const Tensor&, Memory>(&tensor::ReadAsync),
               "source"_a, "destination"_a, keepQueue, nb::keep_alive<0, 2>());
    module.def("read", &ReadBytes, "source"_a);
    module.def("copy",
               nb::overload_cast<CommandQueue&, const Tensor&, const Tensor&>(&tensor::Copy),
               "queue"_a, "destination"_a, "source"_a, keepQueue);
    module.def("copy", nb::overload_cast<const Tensor&, const Tensor&>(&tensor::Copy),
               "destination"_a, "source"_a, keepQueue);
    module.def("fill", static_cast<QueuedBytes>(&tensor::Fill), "queue"_a, "destination"_a,
               "element"_a, keepQueue);
    module.def("fill", static_cast<CurrentBytes>(&tensor::Fill), "destination"_a, "element"_a,
               keepQueue);
    module.def("contiguous", nb::overload_cast<CommandQueue&, const Tensor&>(&tensor::Contiguous),
               "queue"_a, "source"_a);
    module.def("contiguous", nb::overload_cast<const Tensor&>(&tensor::Contiguous), "source"_a);
    module.def("clone", nb::overload_cast<CommandQueue&, const Tensor&>(&tensor::Clone), "queue"_a,
               "source"_a);
    module.def("clone", nb::overload_cast<const Tensor&>(&tensor::Clone), "source"_a);
}

} // namespace chrono_compute::python

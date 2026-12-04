// SPDX-License-Identifier: BSD-3-Clause
#include "chrono_compute/device/runtime.h"

#include <optional>
#include <string>
#include <utility>

#include <nanobind/stl/string.h>
#include <nanobind/stl/variant.h>

#include "bindings.h"
#include "chrono_compute/nanobind/casters.h"

namespace chrono_compute::python {

using namespace nb::literals;

namespace {

struct KeepQueueAlive {
    static void precall(PyObject**, size_t, nb::detail::cleanup_list*) {}

    static void postcall(PyObject**, size_t, nb::handle result) {
        const auto& operation = nb::cast<const device::Operation&>(result);
        if (operation.queue) {
            nb::keep_alive_obj(result, CastQueue(*operation.queue));
        }
    }
};

template <class Scope, class Target> class ContextScope {
  public:
    explicit ContextScope(Target target) : m_target(target) {}

    void Enter() {
        m_scope.emplace(m_target);
    }
    void Exit() {
        m_scope.reset();
    }

  private:
    Target m_target;
    std::optional<Scope> m_scope;
};

using DeviceScope = ContextScope<device::ScopedDevice, device::Ref<device::Device>>;
using QueueScope = ContextScope<device::ScopedQueue, device::CommandQueue&>;

template <class Scope> void BindContextScope(nb::class_<Scope>& scope) {
    scope
        .def(
            "__enter__",
            [](Scope& entered) -> Scope& {
                entered.Enter();
                return entered;
            },
            nb::rv_policy::reference)
        .def(
            "__exit__",
            [](Scope& exited, const nb::object&, const nb::object&, const nb::object&) {
                exited.Exit();
            },
            "exc_type"_a.none(), "exc_value"_a.none(), "traceback"_a.none());
}

} // namespace

void BindDeviceRuntime(nb::module_& module) {
    module.def("current_device",
               [] { return device::Ref<device::Device>(&device::CurrentDevice()); });
    module.def("set_device", &device::SetDevice, "device"_a.none());
    module.def(
        "current_queue", [] { return CastQueue(device::CurrentQueue()); },
        nb::sig("def current_queue() -> CommandQueue"));
    module.def(
        "select_queue",
        [](const device::BufferRange& range) { return CastQueue(device::SelectQueue(range)); },
        "range"_a, nb::sig("def select_queue(range: BufferRange) -> CommandQueue"));

    nb::class_<DeviceScope> deviceScope(module, "ScopedDevice");
    deviceScope.def(nb::init<device::Ref<device::Device>>(), "device"_a);
    BindContextScope(deviceScope);

    nb::class_<QueueScope> queueScope(module, "ScopedQueue");
    queueScope.def(nb::init<device::CommandQueue&>(), "queue"_a, nb::keep_alive<1, 2>());
    BindContextScope(queueScope);

    module.def("create_buffer", nb::overload_cast<uint64_t, std::string>(&device::CreateBuffer),
               "bytes"_a, "label"_a = "");
    module.def("create_buffer",
               nb::overload_cast<util::Span<const std::byte>, std::string>(&device::CreateBuffer),
               "data"_a, "label"_a = "");
    module.def(
        "borrow",
        [](const nb::object& memory, std::string label) {
            return BorrowPythonMemory(device::CurrentDevice(), memory, std::move(label));
        },
        "memory"_a, "label"_a = "",
        nb::sig("def borrow(memory: collections.abc.Buffer, label: str = '') -> Buffer"));
    module.def("write", &device::Write, "destination"_a, "bytes"_a,
               nb::call_policy<KeepQueueAlive>());
    module.def("copy", &device::Copy, "destination"_a, "source"_a,
               nb::call_policy<KeepQueueAlive>());
    module.def("fill", &device::Fill, "destination"_a, "value"_a,
               nb::call_policy<KeepQueueAlive>());
    module.def("upload", &device::Upload, "bytes"_a);
    module.def("read_async", nb::overload_cast<const device::BufferRange&>(&device::ReadAsync),
               "source"_a, nb::call_policy<KeepQueueAlive>());
    module.def(
        "read_async",
        nb::overload_cast<const device::BufferRange&, util::Span<std::byte>>(&device::ReadAsync),
        "source"_a, "destination"_a, nb::call_policy<KeepQueueAlive>(), nb::keep_alive<0, 2>());
    module.def(
        "read",
        [](const device::BufferRange& source) {
            const device::Download download = device::ReadAsync(source);
            const util::Span<const std::byte> bytes = download.Bytes();
            return nb::bytes(bytes.data(), bytes.size());
        },
        "source"_a);
    module.def(
        "launch",
        [](const device::EntryPointInfo& entry, const device::Extent& extent,
           util::Span<const std::byte> params) { return device::Launch(entry, extent, params); },
        "entry"_a, "extent"_a, "params"_a = nb::bytes("", 0), nb::call_policy<KeepQueueAlive>());
    module.def("follow", &device::Follow, "operation"_a);
    module.def("mark", &device::Mark, nb::call_policy<KeepQueueAlive>());
    module.def("flush", &device::Flush, nb::call_policy<KeepQueueAlive>());
    module.def("synchronize", &device::Synchronize, nb::call_guard<nb::gil_scoped_release>());
}

} // namespace chrono_compute::python

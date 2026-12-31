// SPDX-License-Identifier: BSD-3-Clause

#include <cstddef>
#include <cstdint>
#include <functional>
#include <optional>
#include <string>

#include <nanobind/nanobind.h>
#include <nanobind/stl/optional.h>
#include <nanobind/stl/string.h>
#include <nanobind/stl/vector.h>

#include "bindings.h"
#include "chrono_compute/runtime/array/AnyArray.h"
#include "chrono_compute/runtime/core/Error.h"
#include "chrono_compute/runtime/device/Buffer.h"
#include "chrono_compute/runtime/device/Capture.h"
#include "chrono_compute/runtime/device/Device.h"
#include "chrono_compute/runtime/device/Event.h"
#include "chrono_compute/runtime/device/GpuZone.h"
#include "chrono_compute/runtime/device/KernelLoad.h"
#include "chrono_compute/runtime/device/Mailbox.h"
#include "chrono_compute/runtime/device/Readback.h"
#include "chrono_compute/runtime/device/Stream.h"
#include "chrono_compute/runtime/module/Launch.h"
#include "chrono_compute/runtime/types/DataType.h"

namespace nb = nanobind;
using namespace nb::literals;

namespace chrono_compute::python {

namespace {

struct DeviceScope {
    Device device;
    std::optional<ScopedDevice> scope;
};

struct StreamScope {
    Stream stream;
    ScopedStreamOptions options;
    std::optional<ScopedStream> scope;
};

struct GpuZoneScope {
    ProfileName name;
    Stream stream;
    std::optional<ScopedGpuZone> scope;
};

struct CaptureScope {
    Stream stream;
    std::optional<ScopedCapture> scope;
    std::optional<Graph> graph;
};

CaptureCondition DescribeCondition(const AnyArray& condition)
{
    const bool is_int32 = condition.GetDtype() == dtype_for<int32_t>;
    if (!is_int32 || condition.GetSize() == 0)
        throw ArgumentError("A capture condition is a nonempty int32 array");

    return {condition.GetBuffer(), condition.GetOffset()};
}

std::function<void()> BindKeywords(
    const std::optional<nb::callable>& body,
    const nb::kwargs& kwargs
)
{
    if (!body)
        return {};

    return [body = *body, kwargs] { body(**kwargs); };
}

void BindKernelLoads(nb::module_& module)
{
    nb::enum_<KernelStage>(module, "KernelStage")
        .value("GENERATING", KernelStage::Generating)
        .value("COMPILING", KernelStage::Compiling);

    nb::class_<LoadingKernel>(module, "LoadingKernel")
        .def_ro("name", &LoadingKernel::name)
        .def_ro("stage", &LoadingKernel::stage)
        .def_ro("elapsed_seconds", &LoadingKernel::elapsed_seconds);

    nb::class_<KernelProgress>(module, "KernelProgress")
        .def_ro("loading", &KernelProgress::loading)
        .def_ro("queued_count", &KernelProgress::queued_count)
        .def_ro("loaded_count", &KernelProgress::loaded_count);

    nb::class_<KernelLoad>(module, "KernelLoad")
        .def_prop_ro("remaining_count", &KernelLoad::GetRemainingCount)
        .def_prop_ro("is_complete", &KernelLoad::IsComplete)
        .def("synchronize", &KernelLoad::Synchronize, nb::call_guard<nb::gil_scoped_release>());
}

void BindDevice(nb::module_& module)
{
    nb::enum_<BackendKind>(module, "BackendKind")
        .value("VULKAN", BackendKind::Vulkan)
        .value("CUDA", BackendKind::Cuda)
        .value("HIP", BackendKind::Hip)
        .value("METAL", BackendKind::Metal)
        .value("CPU", BackendKind::Cpu);

    nb::enum_<Determinism>(module, "Determinism")
        .value("NOT_GUARANTEED", Determinism::NotGuaranteed)
        .value("RUN_TO_RUN", Determinism::RunToRun);
    nb::class_<DeviceConfig>(module, "DeviceConfig")
        .def(
            "__init__",
            [](DeviceConfig* config,
               Determinism determinism,
               int32_t max_records_per_thread,
               std::optional<size_t> memory_budget) {
                new (config) DeviceConfig{determinism, max_records_per_thread, memory_budget};
            },
            "determinism"_a = DeviceConfig().determinism,
            "max_records_per_thread"_a = DeviceConfig().max_records_per_thread,
            "memory_budget"_a = nb::none()
        )
        .def_ro("determinism", &DeviceConfig::determinism)
        .def_ro("max_records_per_thread", &DeviceConfig::max_records_per_thread)
        .def_ro("memory_budget", &DeviceConfig::memory_budget);

    nb::class_<Device>(module, "Device")
        .def(
            "__init__",
            [](Device* device, const std::string& alias) { new (device) Device(GetDevice(alias)); },
            "alias"_a
        )
        .def_prop_ro("name", &Device::GetName)
        .def_prop_ro("alias", &Device::GetAlias)
        .def_prop_ro("backend_kind", &Device::GetBackendKind)
        .def_prop_ro("is_cpu", &Device::IsCpu)
        .def_prop_ro("is_lost", &Device::IsLost)
        .def_prop_ro("supports_ray_tracing", &Device::SupportsRayTracing)
        .def_prop_ro("supports_hardware_textures", &Device::SupportsHardwareTextures)
        .def("is_on_same_gpu", &Device::IsOnSameGpu, "other"_a)
        .def("shares_memory", &Device::SharesMemory, "other"_a)
        .def_prop_ro("total_memory", &Device::GetTotalMemory)
        .def_prop_ro("free_memory", &Device::GetFreeMemory)
        .def("get_memory_report", &Device::GetMemoryReport)
        .def(
            "load_kernels",
            [](const Device& device, const std::vector<Kernel>& kernels) {
                return LoadKernels(kernels, device);
            },
            "kernels"_a
        )
        .def("get_kernel_progress", &Device::GetKernelProgress)
        .def_prop_rw("config", &Device::GetConfig, &Device::SetConfig)
        .def_prop_rw("stream", &Device::GetStream, &Device::SetStream)
        .def("synchronize", &Device::Synchronize, nb::call_guard<nb::gil_scoped_release>())
        .def("__eq__", &Device::operator==, nb::sig("def __eq__(self, other: object, /) -> bool"))
        .def("__repr__", [](const Device& device) { return "Device(" + device.GetAlias() + ")"; });
    nb::implicitly_convertible<std::string, Device>();

    module.def("get_devices", &GetDevices);
    module.def(
        "get_device",
        [](const std::optional<std::string>& alias) {
            return alias ? GetDevice(*alias) : GetDevice();
        },
        "alias"_a = nb::none()
    );
    module.def("set_device", [](const DeviceArgument& device) { SetDevice(device); }, "device"_a);
    module.def("synchronize", [] { Synchronize(); }, nb::call_guard<nb::gil_scoped_release>());

    nb::class_<DeviceScope>(module, "ScopedDevice")
        .def(
            "__init__",
            [](DeviceScope* scope, const DeviceArgument& device) {
                new (scope) DeviceScope{device, {}};
            },
            "device"_a
        )
        .def_prop_ro("device", [](const DeviceScope& scope) { return scope.device; })
        .def(
            "__enter__",
            [](DeviceScope& scope) {
                scope.scope.emplace(scope.device);
                return scope.device;
            }
        )
        .def(
            "__exit__",
            [](DeviceScope& scope, nb::handle, nb::handle, nb::handle) { scope.scope.reset(); },
            "exc_type"_a.none(),
            "exc_value"_a.none(),
            "traceback"_a.none()
        );
}

void BindStream(nb::module_& module)
{
    nb::enum_<QueueKind>(module, "QueueKind")
        .value("COMPUTE", QueueKind::Compute)
        .value("COPY", QueueKind::Copy)
        .value("GRAPHICS", QueueKind::Graphics);

    nb::enum_<QueueAccess>(module, "QueueAccess")
        .value("SHARED", QueueAccess::Shared)
        .value("EXCLUSIVE", QueueAccess::Exclusive);

    nb::class_<Stream>(module, "Stream")
        .def(
            "__init__",
            [](Stream* stream,
               const std::optional<DeviceArgument>& device,
               int priority,
               QueueKind queue_kind,
               QueueAccess queue_access) {
                new (stream) Stream(ChooseDevice(device), {queue_kind, priority, queue_access});
            },
            "device"_a = nb::none(),
            "priority"_a = 0,
            "queue_kind"_a = QueueKind::Compute,
            "queue_access"_a = QueueAccess::Shared
        )
        .def_prop_ro("device", [](const Stream& stream) { return stream.GetDevice(); })
        .def_prop_ro("priority", &Stream::GetPriority)
        .def_prop_ro("queue_kind", &Stream::GetQueueKind)
        .def_prop_ro("queue_access", &Stream::GetQueueAccess)
        .def_prop_ro("is_complete", &Stream::IsComplete)
        .def_prop_ro("is_capturing", &Stream::IsCapturing)
        .def(
            "copy_from_host",
            [](const Stream& stream, const Buffer& target, size_t offset, nb::bytes data) {
                stream.CopyFromHost(target, offset, data.c_str(), data.size());
            },
            "target"_a,
            "offset"_a,
            "data"_a
        )
        .def(
            "copy_to_host",
            [](const Stream& stream, const Buffer& source, size_t offset, size_t size) {
                std::string data(size, '\0');
                {
                    const nb::gil_scoped_release unlocked;
                    stream.CopyToHost(source, offset, data.data(), size);
                }
                return nb::bytes(data.data(), size);
            },
            "source"_a,
            "offset"_a,
            "size"_a
        )
        .def("copy_to_host_async", &Stream::CopyToHostAsync, "source"_a, "offset"_a, "size"_a)
        .def(
            "record_event",
            [](const Stream& stream, const std::optional<Event>& event) {
                if (!event)
                    return stream.RecordEvent();
                stream.RecordEvent(*event);
                return *event;
            },
            "event"_a = nb::none()
        )
        .def("wait_event", &Stream::WaitEvent, "event"_a)
        .def("wait_stream", &Stream::WaitStream, "other"_a)
        .def("flush", &Stream::Flush)
        .def("synchronize", &Stream::Synchronize, nb::call_guard<nb::gil_scoped_release>())
        .def("__eq__", &Stream::operator==, nb::sig("def __eq__(self, other: object, /) -> bool"));

    nb::class_<StreamScope>(module, "ScopedStream")
        .def(
            "__init__",
            [](StreamScope* scope, const Stream& stream, bool sync_enter, bool sync_exit) {
                new (scope) StreamScope{stream, {sync_enter, sync_exit}, {}};
            },
            "stream"_a,
            "sync_enter"_a = true,
            "sync_exit"_a = false
        )
        .def_prop_ro("stream", [](const StreamScope& scope) { return scope.stream; })
        .def(
            "__enter__",
            [](StreamScope& scope) {
                scope.scope.emplace(scope.stream, scope.options);
                return scope.stream;
            }
        )
        .def(
            "__exit__",
            [](StreamScope& scope, nb::handle, nb::handle, nb::handle) { scope.scope.reset(); },
            "exc_type"_a.none(),
            "exc_value"_a.none(),
            "traceback"_a.none()
        );
}

void BindEvent(nb::module_& module)
{
    nb::class_<Event>(module, "Event")
        .def(
            "__init__",
            [](Event* event, const std::optional<DeviceArgument>& device, bool enable_timing) {
                new (event) Event(ChooseDevice(device), {enable_timing});
            },
            "device"_a = nb::none(),
            "enable_timing"_a = false
        )
        .def_prop_ro("device", [](const Event& event) { return event.GetDevice(); })
        .def_prop_ro("is_complete", &Event::IsComplete)
        .def("synchronize", &Event::Synchronize, nb::call_guard<nb::gil_scoped_release>());

    module.def("get_event_elapsed_time", &GetEventElapsedTime, "start"_a, "end"_a);
}

void BindGpuZone(nb::module_& module)
{
    nb::class_<GpuZoneScope>(module, "ScopedGpuZone")
        .def(
            "__init__",
            [](GpuZoneScope* scope,
               const ProfileNameArgument& name,
               const std::optional<Stream>& stream) {
                const Stream chosen = ChooseStream(stream);
                new (scope) GpuZoneScope{name, chosen, {}};
            },
            "name"_a,
            "stream"_a = nb::none()
        )
        .def_prop_ro("name", [](const GpuZoneScope& scope) { return scope.name; })
        .def_prop_ro("stream", [](const GpuZoneScope& scope) { return scope.stream; })
        .def(
            "__enter__",
            [](GpuZoneScope& scope) -> GpuZoneScope& {
                scope.scope.emplace(scope.name, scope.stream);
                return scope;
            },
            nb::rv_policy::reference
        )
        .def(
            "__exit__",
            [](GpuZoneScope& scope, nb::handle, nb::handle, nb::handle) { scope.scope.reset(); },
            "exc_type"_a.none(),
            "exc_value"_a.none(),
            "traceback"_a.none()
        );
}

void BindCapture(nb::module_& module)
{
    nb::class_<Graph>(module, "Graph").def_prop_ro("device", [](const Graph& graph) {
        return graph.GetDevice();
    });

    module.def(
        "capture_begin",
        [](const std::optional<Stream>& stream) { CaptureBegin(ChooseStream(stream)); },
        "stream"_a = nb::none()
    );
    module.def(
        "capture_end",
        [](const std::optional<Stream>& stream) { return CaptureEnd(ChooseStream(stream)); },
        "stream"_a = nb::none()
    );
    module.def(
        "capture_launch",
        [](const Graph& graph, const std::optional<Stream>& stream) {
            CaptureLaunch(graph, ChooseStream(stream, graph.GetDevice()));
        },
        "graph"_a,
        "stream"_a = nb::none()
    );
    module.def(
        "capture_if",
        [](const AnyArray& condition,
           const std::optional<nb::callable>& on_true,
           const std::optional<nb::callable>& on_false,
           const std::optional<Stream>& stream,
           const nb::kwargs& kwargs) {
            CaptureIf(
                DescribeCondition(condition),
                BindKeywords(on_true, kwargs),
                BindKeywords(on_false, kwargs),
                ChooseStream(stream, condition.GetDevice())
            );
        },
        "condition"_a,
        "on_true"_a = nb::none(),
        "on_false"_a = nb::none(),
        "stream"_a = nb::none(),
        "kwargs"_a,
        nb::sig(
            "def capture_if(condition: array, "
            "on_true: collections.abc.Callable[..., object] | None = None, "
            "on_false: collections.abc.Callable[..., object] | None = None, "
            "stream: Stream | None = None, **kwargs: object) -> None"
        )
    );
    module.def(
        "capture_while",
        [](const AnyArray& condition,
           const nb::callable& while_body,
           int32_t max_iterations,
           const std::optional<Stream>& stream,
           const nb::kwargs& kwargs) {
            CaptureWhile(
                DescribeCondition(condition),
                BindKeywords(while_body, kwargs),
                max_iterations,
                ChooseStream(stream, condition.GetDevice())
            );
        },
        "condition"_a,
        "while_body"_a,
        "max_iterations"_a,
        "stream"_a = nb::none(),
        "kwargs"_a,
        nb::sig(
            "def capture_while(condition: array, "
            "while_body: collections.abc.Callable[..., object], max_iterations: int, "
            "stream: Stream | None = None, **kwargs: object) -> None"
        )
    );

    nb::class_<CaptureScope>(module, "ScopedCapture")
        .def(
            "__init__",
            [](CaptureScope* scope,
               const std::optional<DeviceArgument>& device,
               const std::optional<Stream>& stream) {
                new (scope)
                    CaptureScope{ChooseStream(stream, ChooseDevice(device, stream)), {}, {}};
            },
            "device"_a = nb::none(),
            "stream"_a = nb::none()
        )
        .def_prop_ro("stream", [](const CaptureScope& scope) { return scope.stream; })
        .def_prop_ro("graph", [](const CaptureScope& scope) { return scope.graph; })
        .def(
            "__enter__",
            [](CaptureScope& scope) -> CaptureScope& {
                scope.scope.emplace(scope.stream);
                return scope;
            },
            nb::rv_policy::reference
        )
        .def(
            "__exit__",
            [](CaptureScope& scope, nb::handle exc_type, nb::handle, nb::handle) {
                if (exc_type.is_none())
                    scope.graph = scope.scope->End();
                scope.scope.reset();
            },
            "exc_type"_a.none(),
            "exc_value"_a.none(),
            "traceback"_a.none()
        );
}

void BindMailbox(nb::module_& module)
{
    nb::class_<Mailbox>(module, "Mailbox")
        .def(
            "__init__",
            [](Mailbox* mailbox, const std::optional<DeviceArgument>& device, int slot_count) {
                new (mailbox) Mailbox(ChooseDevice(device), slot_count);
            },
            "device"_a = nb::none(),
            "slot_count"_a = 3
        )
        .def_prop_ro("device", [](const Mailbox& mailbox) { return mailbox.GetDevice(); })
        .def_prop_ro("slot_count", &Mailbox::GetSlotCount)
        .def(
            "begin_write",
            [](const Mailbox& mailbox, const std::optional<Stream>& stream) {
                return mailbox.BeginWrite(ChooseStream(stream, mailbox.GetDevice()));
            },
            "stream"_a = nb::none()
        )
        .def(
            "end_write",
            [](const Mailbox& mailbox, const std::optional<Stream>& stream) {
                mailbox.EndWrite(ChooseStream(stream, mailbox.GetDevice()));
            },
            "stream"_a = nb::none()
        )
        .def(
            "begin_read",
            [](const Mailbox& mailbox, const std::optional<Stream>& stream) {
                return mailbox.BeginRead(ChooseStream(stream, mailbox.GetDevice()));
            },
            "stream"_a = nb::none()
        )
        .def(
            "end_read",
            [](const Mailbox& mailbox, const std::optional<Stream>& stream) {
                mailbox.EndRead(ChooseStream(stream, mailbox.GetDevice()));
            },
            "stream"_a = nb::none()
        );
}

}  // namespace

void BindDevices(nb::module_& module)
{
    BindMemoryReports(module);
    BindKernelLoads(module);
    BindDevice(module);
    BindStream(module);
    BindEvent(module);
    BindGpuZone(module);
    BindCapture(module);
    BindBuffers(module);
    BindMailbox(module);
}

}  // namespace chrono_compute::python

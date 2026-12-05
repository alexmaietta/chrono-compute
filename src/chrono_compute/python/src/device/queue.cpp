// SPDX-License-Identifier: BSD-3-Clause
#include "chrono_compute/device/execution/queue.h"

#include <vector>

#include <nanobind/stl/chrono.h>
#include <nanobind/stl/optional.h>
#include <nanobind/stl/shared_ptr.h>
#include <nanobind/stl/variant.h>
#include <nanobind/stl/vector.h>

#include "bindings.h"
#include "chrono_compute/device/device.h"
#include "chrono_compute/nanobind/casters.h"

namespace chrono_compute::python {

using namespace nb::literals;

nb::object CastQueue(device::CommandQueue& queue) {
    nb::object cast = nb::cast(queue.shared_from_this());
    nb::keep_alive_obj(cast, nb::cast(device::Ref<device::Device>(&queue.GetDevice())));
    return cast;
}

void BindDeviceQueue(nb::module_& module) {
    using device::CommandQueue;

    nb::class_<device::TrafficStats>(module, "TrafficStats")
        .def(nb::init<>())
        .def_rw("uploaded_bytes", &device::TrafficStats::uploadedBytes)
        .def_rw("downloaded_bytes", &device::TrafficStats::downloadedBytes)
        .def_rw("copied_bytes", &device::TrafficStats::copiedBytes)
        .def_rw("barriers", &device::TrafficStats::barriers);

    nb::class_<CommandQueue>(module, "CommandQueue")
        .def("get_device",
             [](const CommandQueue& queue) {
                 return device::Ref<device::Device>(&queue.GetDevice());
             })
        .def_prop_ro("kind", &CommandQueue::Kind)
        .def("write",
             nb::overload_cast<const device::BufferRange&, util::Span<const std::byte>>(
                 &CommandQueue::Write),
             "destination"_a, "bytes"_a)
        .def("copy",
             nb::overload_cast<const device::BufferRange&, const device::BufferRange&>(
                 &CommandQueue::Copy),
             "destination"_a, "source"_a)
        .def("fill", &CommandQueue::Fill, "destination"_a, "value"_a)
        .def("upload", &CommandQueue::Upload, "bytes"_a)
        .def("scratch", &CommandQueue::Scratch, "bytes"_a)
        .def("read_async", nb::overload_cast<const device::BufferRange&>(&CommandQueue::ReadAsync),
             "source"_a)
        .def(
            "read_async",
            [](CommandQueue& queue, const std::vector<device::BufferRange>& sources) {
                return queue.ReadAsync(sources);
            },
            "sources"_a)
        .def("read_async",
             nb::overload_cast<const device::BufferRange&, util::Span<std::byte>>(
                 &CommandQueue::ReadAsync),
             "source"_a, "destination"_a, nb::keep_alive<0, 3>())
        .def("write",
             nb::overload_cast<const device::Texture&, const device::TextureRegion&,
                               util::Span<const std::byte>>(&CommandQueue::Write),
             "destination"_a, "region"_a, "bytes"_a)
        .def("read_async",
             nb::overload_cast<const device::Texture&, const device::TextureRegion&>(
                 &CommandQueue::ReadAsync),
             "source"_a, "region"_a)
        .def("copy",
             nb::overload_cast<const device::Texture&, const device::TextureRegion&,
                               const device::Texture&, const device::TextureRegion&>(
                 &CommandQueue::Copy),
             "destination"_a, "to"_a, "source"_a, "from_"_a)
        .def("copy",
             nb::overload_cast<const device::Texture&, const device::TextureRegion&,
                               const device::BufferRange&>(&CommandQueue::Copy),
             "destination"_a, "to"_a, "source"_a)
        .def("copy",
             nb::overload_cast<const device::BufferRange&, const device::Texture&,
                               const device::TextureRegion&>(&CommandQueue::Copy),
             "destination"_a, "source"_a, "from_"_a)
        .def("generate_mips", &CommandQueue::GenerateMips, "texture"_a)
        .def(
            "launch",
            [](CommandQueue& queue, const device::EntryPointInfo& entry,
               const device::Extent& extent,
               util::Span<const std::byte> params) { return queue.Launch(entry, extent, params); },
            "entry"_a, "extent"_a, "params"_a = nb::bytes("", 0))
        .def(
            "launch",
            [](CommandQueue& queue, const device::EntryPointInfo& entry,
               const device::Extent& extent, util::Span<const std::byte> params,
               const std::vector<device::Access>& accesses) {
                return queue.Launch(entry, extent, params, accesses);
            },
            "entry"_a, "extent"_a, "params"_a, "accesses"_a)
        .def(
            "launch",
            [](CommandQueue& queue, const device::Graph& graph) { return queue.Launch(graph); },
            "graph"_a)
        .def(
            "capture",
            [](CommandQueue& queue, const nb::callable& record) {
                return queue.Capture(
                    [&record](CommandQueue& recorder) { record(CastQueue(recorder)); });
            },
            "record"_a,
            nb::sig("def capture(self, record: collections.abc.Callable[[CommandQueue], object]) "
                    "-> Graph"))
        .def("follow", &CommandQueue::Follow, "operation"_a)
        .def("mark", &CommandQueue::Mark)
        .def("flush", &CommandQueue::Flush)
        .def("wait", nb::overload_cast<uint64_t>(&CommandQueue::Wait), "value"_a,
             nb::call_guard<nb::gil_scoped_release>())
        .def("wait_idle", &CommandQueue::WaitIdle, nb::call_guard<nb::gil_scoped_release>())
        .def("submitted", &CommandQueue::Submitted)
        .def("completed", &CommandQueue::Completed)
        .def("wait", nb::overload_cast<device::Timeline&, uint64_t>(&CommandQueue::Wait),
             "timeline"_a, "value"_a, nb::call_guard<nb::gil_scoped_release>())
        .def("signal", &CommandQueue::Signal, "timeline"_a, "value"_a)
        .def("native_stream", &CommandQueue::NativeStream)
        .def("follow_stream", &CommandQueue::FollowStream, "stream"_a)
        .def("make_stream_wait", &CommandQueue::MakeStreamWait, "operation"_a, "stream"_a)
        .def("gpu_time", &CommandQueue::GpuTime, "operation"_a);
}

} // namespace chrono_compute::python

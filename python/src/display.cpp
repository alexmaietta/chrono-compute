// SPDX-License-Identifier: BSD-3-Clause

#include <cstdint>
#include <optional>

#include <nanobind/nanobind.h>
#include <nanobind/stl/optional.h>
#include <nanobind/stl/variant.h>
#include <nanobind/stl/vector.h>

#include "bindings.h"
#include "chrono_compute/runtime/display/Swapchain.h"

namespace nb = nanobind;
using namespace nb::literals;

namespace chrono_compute::python {

namespace {

void* ToPointer(uintptr_t address)
{
    return reinterpret_cast<void*>(address);
}

uintptr_t ToAddress(const void* pointer)
{
    return reinterpret_cast<uintptr_t>(pointer);
}

void BindSurfaces(nb::module_& display)
{
    using namespace chrono_compute::display;

    nb::class_<WaylandSurface>(display, "WaylandSurface")
        .def(
            "__init__",
            [](WaylandSurface* native, uintptr_t display_address, uintptr_t surface_address) {
                new (native) WaylandSurface{ToPointer(display_address), ToPointer(surface_address)};
            },
            "display"_a,
            "surface"_a
        )
        .def_prop_ro(
            "display", [](const WaylandSurface& native) { return ToAddress(native.display); }
        )
        .def_prop_ro("surface", [](const WaylandSurface& native) {
            return ToAddress(native.surface);
        });

    nb::class_<XlibSurface>(display, "XlibSurface")
        .def(
            "__init__",
            [](XlibSurface* native, uintptr_t display_address, unsigned long window) {
                new (native) XlibSurface{ToPointer(display_address), window};
            },
            "display"_a,
            "window"_a
        )
        .def_prop_ro("display", [](const XlibSurface& native) { return ToAddress(native.display); })
        .def_ro("window", &XlibSurface::window);

    nb::class_<XcbSurface>(display, "XcbSurface")
        .def(
            "__init__",
            [](XcbSurface* native, uintptr_t connection_address, uint32_t window) {
                new (native) XcbSurface{ToPointer(connection_address), window};
            },
            "connection"_a,
            "window"_a
        )
        .def_prop_ro(
            "connection", [](const XcbSurface& native) { return ToAddress(native.connection); }
        )
        .def_ro("window", &XcbSurface::window);

    nb::class_<Win32Surface>(display, "Win32Surface")
        .def(
            "__init__",
            [](Win32Surface* native, uintptr_t instance_address, uintptr_t window_address) {
                new (native) Win32Surface{ToPointer(instance_address), ToPointer(window_address)};
            },
            "instance"_a,
            "window"_a
        )
        .def_prop_ro(
            "instance", [](const Win32Surface& native) { return ToAddress(native.instance); }
        )
        .def_prop_ro("window", [](const Win32Surface& native) { return ToAddress(native.window); });

    nb::class_<MetalLayerSurface>(display, "MetalLayerSurface")
        .def(
            "__init__",
            [](MetalLayerSurface* native, uintptr_t layer_address) {
                new (native) MetalLayerSurface{ToPointer(layer_address)};
            },
            "layer"_a
        )
        .def_prop_ro("layer", [](const MetalLayerSurface& native) {
            return ToAddress(native.layer);
        });

    nb::class_<HeadlessSurface>(display, "HeadlessSurface").def(nb::init<>());
}

void BindSwapchain(nb::module_& display)
{
    using namespace chrono_compute::display;

    nb::enum_<PresentMode>(display, "PresentMode")
        .value("FIFO", PresentMode::Fifo)
        .value("MAILBOX", PresentMode::Mailbox)
        .value("IMMEDIATE", PresentMode::Immediate);
    nb::enum_<ColorSpace>(display, "ColorSpace")
        .value("SRGB", ColorSpace::Srgb)
        .value("HDR10", ColorSpace::Hdr10)
        .value("SC_RGB", ColorSpace::ScRgb);

    nb::class_<Swapchain>(display, "Swapchain")
        .def(
            "__init__",
            [](Swapchain* swapchain,
               const Stream& stream,
               const NativeSurface& surface,
               uint32_t width,
               uint32_t height,
               PresentMode present_mode) {
                new (swapchain) Swapchain(stream, surface, {width, height, present_mode});
            },
            "stream"_a,
            "surface"_a,
            "width"_a,
            "height"_a,
            "present_mode"_a = PresentMode::Fifo
        )
        .def(
            "__init__",
            [](Swapchain* swapchain,
               const DeviceArgument& device,
               const NativeSurface& surface,
               uint32_t width,
               uint32_t height,
               PresentMode present_mode) {
                new (swapchain) Swapchain(device, surface, {width, height, present_mode});
            },
            "device"_a,
            "surface"_a,
            "width"_a,
            "height"_a,
            "present_mode"_a = PresentMode::Fifo
        )
        .def_prop_ro("device", [](const Swapchain& swapchain) { return swapchain.GetDevice(); })
        .def_prop_ro("width", &Swapchain::GetWidth)
        .def_prop_ro("height", &Swapchain::GetHeight)
        .def_prop_ro("color_space", &Swapchain::GetColorSpace)
        .def("list_color_spaces", &Swapchain::ListColorSpaces)
        .def("set_color_space", &Swapchain::SetColorSpace, "color_space"_a)
        .def("resize", &Swapchain::Resize, "width"_a, "height"_a)
        .def(
            "present",
            [](const Swapchain& swapchain,
               const AnyArray& pixels,
               const std::optional<Stream>& stream) {
                const Stream chosen = ChooseStream(stream, pixels.GetDevice());
                const nb::gil_scoped_release unlocked;
                swapchain.Present(pixels, chosen);
            },
            "pixels"_a,
            "stream"_a = nb::none()
        )
        .def(
            "present",
            [](const Swapchain& swapchain,
               const Texture& texture,
               const std::optional<Stream>& stream) {
                const Stream chosen = ChooseStream(stream, texture.GetDevice());
                const nb::gil_scoped_release unlocked;
                swapchain.Present(texture, chosen);
            },
            "texture"_a,
            "stream"_a = nb::none()
        );
}

}  // namespace

void BindDisplay(nb::module_& module)
{
    nb::module_ display = module.def_submodule("_display");
    BindSurfaces(display);
    BindSwapchain(display);
}

}  // namespace chrono_compute::python

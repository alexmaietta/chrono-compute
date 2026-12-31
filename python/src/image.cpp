// SPDX-License-Identifier: BSD-3-Clause

#include <cstdint>
#include <optional>

#include <nanobind/nanobind.h>
#include <nanobind/stl/optional.h>

#include "bindings.h"
#include "chrono_compute/image/Colors.h"
#include "chrono_compute/image/Outline.h"
#include "chrono_compute/python/value_casters.h"
#include "chrono_compute/runtime/array/AnyArray.h"

namespace nb = nanobind;
using namespace nb::literals;

namespace chrono_compute::python {

namespace {

void BindPacking(nb::module_& image)
{
    image.def(
        "decode_srgb",
        [](const AnyArray& pixels,
           const std::optional<AnyArray>& out,
           const std::optional<Stream>& stream) {
            const Stream chosen = ChooseStream(stream, pixels.GetDevice());
            if (!out)
                return image::DecodeSrgb(pixels, chosen);

            image::DecodeSrgb(pixels, *out, chosen);
            return *out;
        },
        "pixels"_a,
        "out"_a = nb::none(),
        "stream"_a = nb::none()
    );
    image.def("linear_to_srgb", &image::LinearToSrgb, "color"_a);
    image.def("srgb_to_linear", &image::SrgbToLinear, "color"_a);
    image.def(
        "pack_rgb8",
        [](const AnyArray& pixels,
           const std::optional<AnyArray>& out,
           const std::optional<Stream>& stream) {
            const Stream chosen = ChooseStream(stream, pixels.GetDevice());
            if (!out)
                return image::PackRgb8(pixels, chosen);

            image::PackRgb8(pixels, *out, chosen);
            return *out;
        },
        "pixels"_a,
        "out"_a = nb::none(),
        "stream"_a = nb::none()
    );
    image.def(
        "encode_srgb",
        [](const AnyArray& pixels,
           float exposure,
           const std::optional<AnyArray>& out,
           const std::optional<Stream>& stream) {
            const Stream chosen = ChooseStream(stream, pixels.GetDevice());
            if (!out)
                return image::EncodeSrgb(pixels, chosen, exposure);

            image::EncodeSrgb(pixels, *out, chosen, exposure);
            return *out;
        },
        "pixels"_a,
        "exposure"_a = 0.0f,
        "out"_a = nb::none(),
        "stream"_a = nb::none()
    );
    image.def(
        "encode_hdr10",
        [](const AnyArray& pixels,
           float white_nits,
           const std::optional<AnyArray>& out,
           const std::optional<Stream>& stream) {
            const Stream chosen = ChooseStream(stream, pixels.GetDevice());
            if (!out)
                return image::EncodeHdr10(pixels, chosen, white_nits);

            image::EncodeHdr10(pixels, *out, chosen, white_nits);
            return *out;
        },
        "pixels"_a,
        "white_nits"_a = 203.0f,
        "out"_a = nb::none(),
        "stream"_a = nb::none()
    );
}

void BindColorizing(nb::module_& image)
{
    nb::enum_<image::Colormap>(image, "Colormap")
        .value("GRAYSCALE", image::Colormap::Grayscale)
        .value("TURBO", image::Colormap::Turbo)
        .value("VIRIDIS", image::Colormap::Viridis);
    nb::enum_<image::Scale>(image, "Scale")
        .value("LINEAR", image::Scale::Linear)
        .value("LOG", image::Scale::Log);

    image.def(
        "measure_range",
        [](const AnyArray& values, image::Scale scale, const std::optional<Stream>& stream) {
            const Stream chosen = ChooseStream(stream, values.GetDevice());
            return image::MeasureRange(values, chosen, scale);
        },
        "values"_a,
        nb::kw_only(),
        "scale"_a = image::Scale::Linear,
        "stream"_a = nb::none()
    );
    image.def(
        "colorize_scalars",
        [](const AnyArray& values,
           image::Colormap colormap,
           std::optional<float> low,
           std::optional<float> high,
           image::Scale scale,
           bool reversed,
           const std::optional<AnyArray>& out,
           const std::optional<Stream>& stream) {
            const image::ScalarColors colors = {colormap, low, high, scale, reversed};
            const Stream chosen = ChooseStream(stream, values.GetDevice());
            if (!out)
                return image::ColorizeScalars(values, chosen, colors);

            image::ColorizeScalars(values, *out, chosen, colors);
            return *out;
        },
        "values"_a,
        nb::kw_only(),
        "colormap"_a = image::Colormap::Grayscale,
        "low"_a = nb::none(),
        "high"_a = nb::none(),
        "scale"_a = image::Scale::Linear,
        "reversed"_a = false,
        "out"_a = nb::none(),
        "stream"_a = nb::none()
    );
    image.def(
        "colorize_directions",
        [](const AnyArray& directions,
           const std::optional<AnyArray>& out,
           const std::optional<Stream>& stream) {
            const Stream chosen = ChooseStream(stream, directions.GetDevice());
            if (!out)
                return image::ColorizeDirections(directions, chosen);

            image::ColorizeDirections(directions, *out, chosen);
            return *out;
        },
        "directions"_a,
        "out"_a = nb::none(),
        "stream"_a = nb::none()
    );
    image.def(
        "colorize_ids",
        [](const AnyArray& ids,
           std::optional<int64_t> background,
           const std::optional<AnyArray>& out,
           const std::optional<Stream>& stream) {
            const Stream chosen = ChooseStream(stream, ids.GetDevice());
            if (!out)
                return image::ColorizeIds(ids, chosen, background);

            image::ColorizeIds(ids, *out, chosen, background);
            return *out;
        },
        "ids"_a,
        "background"_a = nb::none(),
        "out"_a = nb::none(),
        "stream"_a = nb::none()
    );
}

void BindOutline(nb::module_& image)
{
    const image::Outline defaults;
    image.def(
        "outline_ids",
        [](const AnyArray& ids,
           const AnyArray& outlined,
           const AnyArray& image,
           const Vec3& color,
           int32_t width,
           int32_t dash_length,
           const std::optional<AnyArray>& visible_ids,
           const Vec2i& window_origin,
           const std::optional<Stream>& stream) {
            const Stream chosen = ChooseStream(stream, ids.GetDevice());
            const auto visible =
                visible_ids ? std::optional<image::VisibleIds>({*visible_ids, window_origin})
                            : std::nullopt;
            image::OutlineIds(ids, outlined, image, chosen, {color, width, dash_length}, visible);
        },
        "ids"_a,
        "outlined"_a,
        "image"_a,
        nb::kw_only(),
        "color"_a = defaults.color,
        "width"_a = defaults.width,
        "dash_length"_a = defaults.dash_length,
        "visible_ids"_a = nb::none(),
        "window_origin"_a = Vec2i{0, 0},
        "stream"_a = nb::none()
    );
}

}  // namespace

void BindImage(nb::module_& module)
{
    nb::module_ image = module.def_submodule("_image");
    BindPacking(image);
    BindColorizing(image);
    BindOutline(image);
}

}  // namespace chrono_compute::python

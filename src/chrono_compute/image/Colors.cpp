// SPDX-License-Identifier: BSD-3-Clause

#include "chrono_compute/image/Colors.h"

#include <algorithm>
#include <cmath>
#include <limits>
#include <vector>

#include "ConvertPixels_kernels.h"
#include "chrono_compute/image/Pixels.h"
#include "chrono_compute/runtime/array/Array.h"
#include "chrono_compute/runtime/core/Error.h"
#include "chrono_compute/runtime/texture/SrgbCurve.h"
#include "chrono_compute/runtime/utils/ItemView.h"

namespace chrono_compute::image {

namespace {

using utils::ViewItems;

AnyArray PrepareImage(const AnyArray& image, const Stream& stream)
{
    RequireSameDevice(stream.GetDevice(), image.GetDevice());

    const ScalarType type = image.GetDtype().scalar_type;
    const bool has_known_channels =
        type == ScalarType::UInt8 || type == ScalarType::Float16 || type == ScalarType::Float32;
    if (!has_known_channels)
        throw ArgumentError(
            "Channels are uint8, float16 or float32, not {}", image.GetDtype().GetName()
        );

    return JoinChannels(image.Contiguous(stream));
}

template <typename Color>
AnyArray EmptyColors(const std::vector<int32_t>& shape, const Stream& stream)
{
    return Empty(shape, dtype_for<Color>, stream.GetDevice());
}

ArrayView<uint8_t, 2> ViewChannels(const AnyArray& image)
{
    const auto pixel_count = static_cast<int32_t>(image.GetSize());
    const auto pixel_size = static_cast<int32_t>(image.GetDtype().GetSize());
    const int32_t channel_count = image.GetDtype().rows;
    const int32_t channel_size = pixel_size / channel_count;

    return {{image.GetPtr()}, {pixel_count, channel_count}, {pixel_size, channel_size}};
}

void RequireValidRange(const ScalarColors& colors)
{
    if (colors.low && colors.high && !(*colors.low < *colors.high))
        throw ArgumentError("The range {} to {} is not ascending", *colors.low, *colors.high);

    const float lowest_end = colors.low.value_or(colors.high.value_or(1.0f));
    if (colors.scale == Scale::Log && !(lowest_end > 0.0f))
        throw ArgumentError("A log color range starts above 0, not at {}", lowest_end);
}

Array<float> FindRange(const AnyArray& values, const ScalarColors& colors, const Stream& stream)
{
    const bool is_fixed = colors.low && colors.high;
    const Array<float> low_and_high = is_fixed ? Empty<float>({2}, stream.GetDevice())
                                               : MeasureRange(values, stream, colors.scale);
    if (colors.low)
        low_and_high[ArraySlice{0, 1}].Fill(*colors.low, stream);
    if (colors.high)
        low_and_high[ArraySlice{1, 2}].Fill(*colors.high, stream);
    return low_and_high;
}

}  // namespace

Vec3 LinearToSrgb(const Vec3& color)
{
    using chrono_compute::LinearToSrgb;
    return {LinearToSrgb(color.x), LinearToSrgb(color.y), LinearToSrgb(color.z)};
}

Vec3 SrgbToLinear(const Vec3& color)
{
    using chrono_compute::SrgbToLinear;
    return {SrgbToLinear(color.x), SrgbToLinear(color.y), SrgbToLinear(color.z)};
}

void PackRgb8(const AnyArray& pixels, const AnyArray& out, const Stream& stream)
{
    const AnyArray image = PrepareImage(pixels, stream);
    const AnyArray colors = PrepareOutput<Vec3ub>(out, image, stream);

    PackPixelsParameters parameters = {};
    parameters.image = ViewChannels(image);
    parameters.colors = ViewItems<Vec3ub>(colors);

    LaunchPixels(PackPixels, parameters, image.GetSize(), stream);
    FinishOutput(out, colors, stream);
}

AnyArray PackRgb8(const AnyArray& pixels, const Stream& stream)
{
    const AnyArray out = EmptyColors<Vec3ub>(JoinChannels(pixels).GetShape(), stream);
    PackRgb8(pixels, out, stream);
    return out;
}

void EncodeSrgb(const AnyArray& pixels, const AnyArray& out, const Stream& stream, float exposure)
{
    RequireFloats(pixels, "Linear colors");

    const AnyArray image = PrepareImage(pixels, stream);
    const AnyArray colors = PrepareOutput<Vec4ub>(out, image, stream);

    EncodePixelsParameters parameters = {};
    parameters.image = ViewChannels(image);
    parameters.colors = ViewItems<Vec4ub>(colors);
    parameters.gain = std::exp2(exposure);

    LaunchPixels(EncodePixels, parameters, image.GetSize(), stream);
    FinishOutput(out, colors, stream);
}

AnyArray EncodeSrgb(const AnyArray& pixels, const Stream& stream, float exposure)
{
    const AnyArray out = EmptyColors<Vec4ub>(JoinChannels(pixels).GetShape(), stream);
    EncodeSrgb(pixels, out, stream, exposure);
    return out;
}

void EncodeHdr10(
    const AnyArray& pixels,
    const AnyArray& out,
    const Stream& stream,
    float white_nits
)
{
    RequireFloats(pixels, "Linear colors");
    if (!(white_nits > 0.0f))
        throw ArgumentError("White needs a brightness above 0 nits, not {}", white_nits);

    const AnyArray image = PrepareImage(pixels, stream);
    const AnyArray colors = PrepareOutput<Vec4>(out, image, stream);

    EncodeHdr10PixelsParameters parameters = {};
    parameters.image = ViewChannels(image);
    parameters.colors = ViewItems<Vec4>(colors);
    parameters.white_nits = white_nits;

    LaunchPixels(EncodeHdr10Pixels, parameters, image.GetSize(), stream);
    FinishOutput(out, colors, stream);
}

AnyArray EncodeHdr10(const AnyArray& pixels, const Stream& stream, float white_nits)
{
    const AnyArray out = EmptyColors<Vec4>(JoinChannels(pixels).GetShape(), stream);
    EncodeHdr10(pixels, out, stream, white_nits);
    return out;
}

void DecodeSrgb(const AnyArray& pixels, const AnyArray& out, const Stream& stream)
{
    const AnyArray image = PrepareImage(pixels, stream);
    const AnyArray colors = PrepareOutput<Vec4>(out, image, stream);

    DecodePixelsParameters parameters = {};
    parameters.image = ViewChannels(image);
    parameters.colors = ViewItems<Vec4>(colors);

    LaunchPixels(DecodePixels, parameters, image.GetSize(), stream);
    FinishOutput(out, colors, stream);
}

AnyArray DecodeSrgb(const AnyArray& pixels, const Stream& stream)
{
    const AnyArray out = EmptyColors<Vec4>(JoinChannels(pixels).GetShape(), stream);
    DecodeSrgb(pixels, out, stream);
    return out;
}

Array<float> MeasureRange(const AnyArray& values, const Stream& stream, Scale scale)
{
    constexpr float infinity = std::numeric_limits<float>::infinity();
    constexpr size_t measuring_thread_limit = 1 << 14;
    const AnyArray scalars = PrepareValues(values, dtype_for<float>, stream);
    const Array<float> low_and_high = Empty<float>({2}, stream.GetDevice());
    low_and_high[ArraySlice{0, 1}].Fill(infinity, stream);
    low_and_high[ArraySlice{1, 2}].Fill(-infinity, stream);

    MeasureEndsParameters parameters = {};
    parameters.values = ViewItems<float>(scalars);
    parameters.low_and_high = low_and_high.GetPtr();
    parameters.is_logarithmic = scale == Scale::Log;

    LaunchPixels(MeasureEnds, parameters, scalars.GetSize(), stream, measuring_thread_limit);
    return low_and_high;
}

void ColorizeScalars(
    const AnyArray& values,
    const AnyArray& out,
    const Stream& stream,
    const ScalarColors& colors
)
{
    RequireValidRange(colors);

    const AnyArray scalars = PrepareValues(values, dtype_for<float>, stream);
    const AnyArray mapped = PrepareOutput<Vec4ub>(out, scalars, stream);
    const Array<float> range = FindRange(scalars, colors, stream);

    MapScalarsParameters parameters = {};
    parameters.values = ViewItems<float>(scalars);
    parameters.colors = ViewItems<Vec4ub>(mapped);
    parameters.low_and_high = range.GetPtr();
    parameters.colormap = static_cast<int32_t>(colors.colormap);
    parameters.is_logarithmic = colors.scale == Scale::Log;
    parameters.is_reversed = colors.is_reversed;

    LaunchPixels(MapScalars, parameters, scalars.GetSize(), stream);
    FinishOutput(out, mapped, stream);
}

AnyArray ColorizeScalars(const AnyArray& values, const Stream& stream, const ScalarColors& colors)
{
    const AnyArray out = EmptyColors<Vec4ub>(values.GetShape(), stream);
    ColorizeScalars(values, out, stream, colors);
    return out;
}

void ColorizeDirections(const AnyArray& directions, const AnyArray& out, const Stream& stream)
{
    RequireFloats(directions, "Directions");

    const AnyArray image = PrepareImage(directions, stream);
    const AnyArray colors = PrepareOutput<Vec4ub>(out, image, stream);

    MapDirectionsParameters parameters = {};
    parameters.directions = ViewChannels(image);
    parameters.colors = ViewItems<Vec4ub>(colors);

    LaunchPixels(MapDirections, parameters, image.GetSize(), stream);
    FinishOutput(out, colors, stream);
}

AnyArray ColorizeDirections(const AnyArray& directions, const Stream& stream)
{
    const AnyArray out = EmptyColors<Vec4ub>(JoinChannels(directions).GetShape(), stream);
    ColorizeDirections(directions, out, stream);
    return out;
}

void ColorizeIds(
    const AnyArray& ids,
    const AnyArray& out,
    const Stream& stream,
    std::optional<int64_t> background
)
{
    const AnyArray integers = PrepareIds(ids, dtype_for<int64_t>, stream);
    const AnyArray colors = PrepareOutput<Vec4ub>(out, integers, stream);

    MapIdsParameters parameters = {};
    parameters.ids = ViewItems<int64_t>(integers);
    parameters.colors = ViewItems<Vec4ub>(colors);
    parameters.background = background.value_or(0);
    parameters.has_background = background.has_value();

    LaunchPixels(MapIds, parameters, integers.GetSize(), stream);
    FinishOutput(out, colors, stream);
}

AnyArray ColorizeIds(const AnyArray& ids, const Stream& stream, std::optional<int64_t> background)
{
    const AnyArray out = EmptyColors<Vec4ub>(ids.GetShape(), stream);
    ColorizeIds(ids, out, stream, background);
    return out;
}

}  // namespace chrono_compute::image

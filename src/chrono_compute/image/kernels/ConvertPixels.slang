// SPDX-License-Identifier: BSD-3-Clause

#include "chrono_compute/image/Colors.slang"
#include "chrono_compute/runtime/atomics/Atomics.slang"
#include "chrono_compute/runtime/types/ArrayView.h"
#include "chrono_compute/runtime/types/Vector.h"

using namespace chrono_compute::image;

float LoadChannel(ArrayView<uint8_t, 2> image, int pixel, int channel)
{
    static const float largest_code = 255.0f;
    uint64_t address = uint64_t(image.Locate(pixel, channel));
    int channel_size = image.strides[1];

    switch (channel_size)
    {
    case 1:
        return float(*Ptr<uint8_t>(address)) / largest_code;
    case 2:
        return float(*Ptr<half>(address));
    default:
        return *Ptr<float>(address);
    }
}

float3 LoadColor(ArrayView<uint8_t, 2> image, int pixel)
{
    return float3(
        LoadChannel(image, pixel, 0), LoadChannel(image, pixel, 1), LoadChannel(image, pixel, 2));
}

float LoadAlpha(ArrayView<uint8_t, 2> image, int pixel)
{
    static const int alpha_channel = 3;
    int channel_count = image.shape[1];

    return channel_count > alpha_channel ? LoadChannel(image, pixel, alpha_channel) : 1.0f;
}

bool IsShown(float value, bool is_logarithmic)
{
    return isfinite(value) && (!is_logarithmic || value > 0.0f);
}

[shader("compute")]
[numthreads(256, 1, 1)]
void PackPixels(uniform ArrayView<uint8_t, 2> image,
                uniform ArrayView<Vec3ub> colors,
                uniform int thread_count,
                uint3 thread: SV_DispatchThreadID)
{
    for (int pixel = int(thread.x); pixel < Length(colors); pixel += thread_count)
        colors[pixel] = Vec3ub(PackUnorm8(LoadColor(image, pixel)));
}

[shader("compute")]
[numthreads(256, 1, 1)]
void EncodePixels(uniform ArrayView<uint8_t, 2> image,
                  uniform ArrayView<Vec4ub> colors,
                  uniform float gain,
                  uniform int thread_count,
                  uint3 thread: SV_DispatchThreadID)
{
    for (int pixel = int(thread.x); pixel < Length(colors); pixel += thread_count)
    {
        uint3 color = EncodeSrgb(gain * LoadColor(image, pixel));
        colors[pixel] = Vec4ub(uint4(color, PackUnorm8(LoadAlpha(image, pixel))));
    }
}

[shader("compute")]
[numthreads(256, 1, 1)]
void EncodeHdr10Pixels(uniform ArrayView<uint8_t, 2> image,
                       uniform ArrayView<Vec4> colors,
                       uniform float white_nits,
                       uniform int thread_count,
                       uint3 thread: SV_DispatchThreadID)
{
    for (int pixel = int(thread.x); pixel < Length(colors); pixel += thread_count)
        colors[pixel] = Vec4(EncodeHdr10(LoadColor(image, pixel), white_nits), LoadAlpha(image, pixel));
}

[shader("compute")]
[numthreads(256, 1, 1)]
void DecodePixels(uniform ArrayView<uint8_t, 2> image,
                  uniform ArrayView<Vec4> colors,
                  uniform int thread_count,
                  uint3 thread: SV_DispatchThreadID)
{
    for (int pixel = int(thread.x); pixel < Length(colors); pixel += thread_count)
    {
        float3 encoded = LoadColor(image, pixel);
        colors[pixel] = Vec4(
            SrgbToLinear(encoded.x), SrgbToLinear(encoded.y), SrgbToLinear(encoded.z),
            LoadAlpha(image, pixel));
    }
}

[shader("compute")]
[numthreads(256, 1, 1)]
void MeasureEnds(uniform ArrayView<float> values,
                 uniform Ptr<float> low_and_high,
                 uniform int is_logarithmic,
                 uniform int thread_count,
                 uint3 thread: SV_DispatchThreadID)
{
    static const float infinity = asfloat(0x7F800000u);
    float low = infinity;
    float high = -infinity;

    for (int pixel = int(thread.x); pixel < Length(values); pixel += thread_count)
    {
        float value = values[pixel];
        if (IsShown(value, is_logarithmic != 0))
        {
            low = min(low, value);
            high = max(high, value);
        }
    }

    AtomicMin(low_and_high, low);
    AtomicMax(low_and_high + 1, high);
}

[shader("compute")]
[numthreads(256, 1, 1)]
void MapScalars(uniform ArrayView<float> values,
                uniform ArrayView<Vec4ub> colors,
                uniform Ptr<float> low_and_high,
                uniform Colormap colormap,
                uniform int is_logarithmic,
                uniform int is_reversed,
                uniform int thread_count,
                uint3 thread: SV_DispatchThreadID)
{
    float low = low_and_high[0];
    float high = low_and_high[1];

    for (int pixel = int(thread.x); pixel < Length(values); pixel += thread_count)
    {
        float value = values[pixel];
        float3 color = float3(0.0f);
        if (IsShown(value, is_logarithmic != 0))
        {
            float position = is_logarithmic != 0 ? FindPosition(log(value), log(low), log(high))
                                                 : FindPosition(value, low, high);
            color = MapColor(colormap, is_reversed != 0 ? 1.0f - position : position);
        }
        colors[pixel] = PackOpaque(color);
    }
}

[shader("compute")]
[numthreads(256, 1, 1)]
void MapDirections(uniform ArrayView<uint8_t, 2> directions,
                   uniform ArrayView<Vec4ub> colors,
                   uniform int thread_count,
                   uint3 thread: SV_DispatchThreadID)
{
    for (int pixel = int(thread.x); pixel < Length(colors); pixel += thread_count)
    {
        float3 direction = LoadColor(directions, pixel);
        bool is_shown = any(direction != 0.0f) && all(isfinite(direction));
        float3 color = is_shown ? 0.5f * direction + 0.5f : float3(0.0f);
        colors[pixel] = PackOpaque(color);
    }
}

[shader("compute")]
[numthreads(256, 1, 1)]
void MapIds(uniform ArrayView<int64_t> ids,
            uniform ArrayView<Vec4ub> colors,
            uniform int64_t background,
            uniform int has_background,
            uniform int thread_count,
            uint3 thread: SV_DispatchThreadID)
{
    for (int pixel = int(thread.x); pixel < Length(ids); pixel += thread_count)
    {
        bool is_background = has_background != 0 && ids[pixel] == background;
        uint3 color = is_background ? uint3(0) : PickIdColor(ids[pixel]);
        colors[pixel] = Vec4ub(uint4(color, opaque));
    }
}

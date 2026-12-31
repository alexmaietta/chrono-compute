// SPDX-License-Identifier: BSD-3-Clause

#pragma once

#include <cstdint>
#include <optional>

#include "chrono_compute/image/Colormap.h"
#include "chrono_compute/runtime/array/AnyArray.h"
#include "chrono_compute/runtime/array/Array.h"
#include "chrono_compute/runtime/types/Vector.h"

namespace chrono_compute::image {

enum class Scale { Linear, Log };

struct ScalarColors {
    Colormap colormap = Colormap::Grayscale;
    std::optional<float> low;
    std::optional<float> high;
    Scale scale = Scale::Linear;
    bool is_reversed = false;
};

Vec3 LinearToSrgb(const Vec3& color);
Vec3 SrgbToLinear(const Vec3& color);

void PackRgb8(const AnyArray& pixels, const AnyArray& out, const Stream& stream);
AnyArray PackRgb8(const AnyArray& pixels, const Stream& stream);

void EncodeSrgb(
    const AnyArray& pixels,
    const AnyArray& out,
    const Stream& stream,
    float exposure = 0.0f
);
AnyArray EncodeSrgb(const AnyArray& pixels, const Stream& stream, float exposure = 0.0f);

void EncodeHdr10(
    const AnyArray& pixels,
    const AnyArray& out,
    const Stream& stream,
    float white_nits = 203.0f
);
AnyArray EncodeHdr10(const AnyArray& pixels, const Stream& stream, float white_nits = 203.0f);

void DecodeSrgb(const AnyArray& pixels, const AnyArray& out, const Stream& stream);
AnyArray DecodeSrgb(const AnyArray& pixels, const Stream& stream);

Array<float> MeasureRange(
    const AnyArray& values,
    const Stream& stream,
    Scale scale = Scale::Linear
);

void ColorizeScalars(
    const AnyArray& values,
    const AnyArray& out,
    const Stream& stream,
    const ScalarColors& colors = {}
);
AnyArray ColorizeScalars(
    const AnyArray& values,
    const Stream& stream,
    const ScalarColors& colors = {}
);

void ColorizeDirections(const AnyArray& directions, const AnyArray& out, const Stream& stream);
AnyArray ColorizeDirections(const AnyArray& directions, const Stream& stream);

void ColorizeIds(
    const AnyArray& ids,
    const AnyArray& out,
    const Stream& stream,
    std::optional<int64_t> background = std::nullopt
);
AnyArray ColorizeIds(
    const AnyArray& ids,
    const Stream& stream,
    std::optional<int64_t> background = std::nullopt
);

}  // namespace chrono_compute::image

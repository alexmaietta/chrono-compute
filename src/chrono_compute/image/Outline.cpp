// SPDX-License-Identifier: BSD-3-Clause

#include "chrono_compute/image/Outline.h"

#include <cstddef>
#include <vector>

#include "Outline_kernels.h"
#include "chrono_compute/image/Pixels.h"
#include "chrono_compute/runtime/array/Array.h"
#include "chrono_compute/runtime/core/Error.h"
#include "chrono_compute/runtime/utils/ItemView.h"

namespace chrono_compute::image {

namespace {

Vec2i MeasureImage(const AnyArray& image)
{
    const std::vector<int32_t>& shape = image.GetShape();
    if (shape.size() < 2)
        throw ArgumentError("Outlines need images of ids, with rows and columns");
    return {shape[shape.size() - 1], shape[shape.size() - 2]};
}

int32_t CountImages(const AnyArray& images, const Vec2i& size)
{
    const size_t pixel_count = static_cast<size_t>(size.x) * static_cast<size_t>(size.y);
    return pixel_count == 0 ? 0 : static_cast<int32_t>(images.GetSize() / pixel_count);
}

}  // namespace

void OutlineIds(
    const AnyArray& ids,
    const AnyArray& outlined,
    const AnyArray& image,
    const Stream& stream,
    const Outline& outline,
    const std::optional<VisibleIds>& visible
)
{
    const Vec2i window_size = MeasureImage(ids);
    if (outlined.GetShape().size() != 1)
        throw ArgumentError("The flags that pick outlined ids have one dimension");
    if (outline.width < 1)
        throw ArgumentError("An outline is at least 1 pixel wide, not {}", outline.width);
    if (outline.dash_length < 1)
        throw ArgumentError("A dash is at least 1 pixel long, not {}", outline.dash_length);

    const VisibleIds shown = visible.value_or(VisibleIds{ids});
    const Vec2i image_size = MeasureImage(shown.ids);
    const Vec2i origin = shown.window_origin;
    const int32_t image_count = CountImages(ids, window_size);
    const bool fits = origin.x >= 0 && origin.y >= 0 && origin.x + window_size.x <= image_size.x &&
                      origin.y + window_size.y <= image_size.y;
    if (!fits || CountImages(shown.ids, image_size) != image_count)
        throw ArgumentError("The ids to outline need a window inside each image of visible ids");

    const AnyArray window_ids = PrepareIds(ids, dtype_for<int32_t>, stream);
    const AnyArray visible_ids = PrepareIds(shown.ids, dtype_for<int32_t>, stream);
    const AnyArray flags = PrepareValues(outlined, dtype_for<uint8_t>, stream);
    const AnyArray colors = PrepareOutput<Vec4ub>(image, visible_ids, stream);
    if (!image.IsContiguous())
        Copy(colors, JoinChannels(image), stream);

    const Vec2i lower = Max(origin - Vec2i{outline.width, outline.width}, Vec2i{0, 0});
    const Vec2i upper = Min(origin + window_size + Vec2i{outline.width, outline.width}, image_size);
    const Vec2i drawn_size = upper - lower;

    DrawOutlinesParameters parameters = {};
    parameters.ids = utils::ViewItems<int32_t>(window_ids);
    parameters.visible_ids = utils::ViewItems<int32_t>(visible_ids);
    parameters.outlined = utils::ViewItems<uint8_t>(flags);
    parameters.colors = utils::ViewItems<Vec4ub>(colors);
    parameters.color = outline.color;
    parameters.outline_width = outline.width;
    parameters.dash_length = outline.dash_length;
    parameters.image_size = image_size;
    parameters.window_origin = origin;
    parameters.window_size = window_size;
    parameters.drawn_origin = lower;
    parameters.drawn_size = drawn_size;
    parameters.pixel_count = image_count * drawn_size.x * drawn_size.y;

    LaunchPixels(DrawOutlines, parameters, static_cast<size_t>(parameters.pixel_count), stream);
    FinishOutput(image, colors, stream);
}

}  // namespace chrono_compute::image

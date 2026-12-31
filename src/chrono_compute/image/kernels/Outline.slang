// SPDX-License-Identifier: BSD-3-Clause

#include "chrono_compute/image/Colors.slang"
#include "chrono_compute/runtime/types/ArrayView.h"
#include "chrono_compute/runtime/types/Vector.h"

using namespace chrono_compute::image;

struct Border
{
    bool is_found;
    bool is_visible;
    int2 inward;
};

struct OutlinedIds
{
    static const int no_id = -1;

    ArrayView<int32_t> ids;
    ArrayView<int32_t> visible_ids;
    ArrayView<uint8_t> flags;
    int2 image_size;
    int2 window_origin;
    int2 window_size;

    int LoadId(int image, int2 position)
    {
        int2 pixel = position - window_origin;
        if (any(pixel < 0) || any(pixel >= window_size))
            return no_id;

        int id = ids[(image * window_size.y + pixel.y) * window_size.x + pixel.x];
        bool is_outlined = id >= 0 && id < Length(flags) && flags[id] != 0;
        return is_outlined ? id : no_id;
    }

    int LoadVisibleId(int image, int2 position)
    {
        return visible_ids[(image * image_size.y + position.y) * image_size.x + position.x];
    }

    Border FindBorder(int image, int2 position, int width)
    {
        Border border = { false, false, int2(0) };
        if (LoadId(image, position) != no_id)
            return border;

        for (int y = -width; y <= width; ++y)
        {
            for (int x = -width; x <= width; ++x)
            {
                int2 offset = int2(x, y);
                int id = LoadId(image, position + offset);
                if (id == no_id)
                    continue;

                border.is_found = true;
                border.is_visible = border.is_visible || LoadVisibleId(image, position + offset) == id;
                border.inward += offset;
            }
        }
        return border;
    }
};

bool IsOnDash(int2 position, int2 inward, int dash_length)
{
    int along = abs(inward.x) > abs(inward.y) ? position.y : position.x;
    return (along / dash_length) % 2 == 0;
}

[shader("compute")]
[numthreads(256, 1, 1)]
void DrawOutlines(uniform ArrayView<int32_t> ids,
                  uniform ArrayView<int32_t> visible_ids,
                  uniform ArrayView<uint8_t> outlined,
                  uniform ArrayView<Vec4ub> colors,
                  uniform Vec3 color,
                  uniform int outline_width,
                  uniform int dash_length,
                  uniform Vec2i image_size,
                  uniform Vec2i window_origin,
                  uniform Vec2i window_size,
                  uniform Vec2i drawn_origin,
                  uniform Vec2i drawn_size,
                  uniform int pixel_count,
                  uniform int thread_count,
                  uint3 thread: SV_DispatchThreadID)
{
    OutlinedIds outlined_ids = { ids, visible_ids, outlined, image_size, window_origin, window_size };

    for (int index = int(thread.x); index < pixel_count; index += thread_count)
    {
        int row = index / drawn_size.x;
        int image = row / drawn_size.y;
        int2 position = drawn_origin + int2(index % drawn_size.x, row % drawn_size.y);

        Border border = outlined_ids.FindBorder(image, position, outline_width);
        if (border.is_found && (border.is_visible || IsOnDash(position, border.inward, dash_length)))
            colors[(image * image_size.y + position.y) * image_size.x + position.x] = PackOpaque(color);
    }
}

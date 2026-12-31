// SPDX-License-Identifier: BSD-3-Clause

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <vector>

#include <gtest/gtest.h>

#include "chrono_compute/image/Outline.h"
#include "chrono_compute/runtime/array/Array.h"
#include "chrono_compute/runtime/core/Error.h"
#include "support/DeviceTest.h"

using namespace chrono_compute;

class IMAGE_outline : public DeviceTest {};

TEST_F(IMAGE_outline, surrounds_chosen_ids_without_crossing_images)
{
    std::vector<int32_t> ids(2 * 3 * 4, -1);
    ids[0] = 1;
    ids[11] = 2;
    Array<int32_t, 3> images = Empty<int32_t, 3>({2, 3, 4}, GetDevice());
    images.Assign(ids, GetStream());
    const Array<uint8_t> outlined(std::vector<uint8_t>{0, 1, 0}, GetStream());
    const Array<Vec4ub, 3> colors = Zeros<Vec4ub, 3>({2, 3, 4}, GetStream());

    image::OutlineIds(images, outlined, colors, GetStream(), {{1.0f, 0.0f, 0.0f}, 1});

    std::vector<Vec4ub> expected(ids.size(), Vec4ub{0, 0, 0, 0});
    expected[1] = expected[4] = expected[5] = Vec4ub{255, 0, 0, 255};
    EXPECT_EQ(colors.List(GetStream()), expected);
}

TEST_F(IMAGE_outline, dashes_the_border_of_ids_that_others_cover)
{
    constexpr int32_t width = 6;
    std::vector<int32_t> window_ids(2 * width, -1);
    std::fill(window_ids.begin() + width, window_ids.end(), 1);
    std::vector<int32_t> visible_ids(4 * width, -1);
    std::fill(visible_ids.begin() + 2 * width, visible_ids.begin() + 3 * width, 1);
    visible_ids[2 * width + 2] = visible_ids[2 * width + 3] = 0;
    visible_ids[2 * width + 4] = visible_ids[2 * width + 5] = 0;
    const Array<int32_t> window(window_ids, GetStream());
    const Array<int32_t> visible(visible_ids, GetStream());
    const Array<uint8_t> outlined(std::vector<uint8_t>{0, 1}, GetStream());
    const Array<Vec4ub, 2> colors = Zeros<Vec4ub, 2>({4, width}, GetStream());

    image::OutlineIds(
        AnyArray(window).Reshape({2, width}),
        outlined,
        colors,
        GetStream(),
        {{1.0f, 0.0f, 0.0f}, 1, 1},
        image::VisibleIds{AnyArray(visible).Reshape({4, width}), {0, 1}}
    );

    std::vector<int> drawn;
    for (const Vec4ub& color : colors.List(GetStream()))
        drawn.push_back(color.w != 0 ? 1 : 0);
    EXPECT_EQ(drawn, (std::vector<int>{0, 0, 0, 0, 0, 0, 1, 1, 1, 0, 1, 0,
                                       0, 0, 0, 0, 0, 0, 1, 1, 1, 0, 1, 0}));
}

TEST_F(IMAGE_outline, rejects_windows_outside_the_visible_image)
{
    const Array<int32_t, 2> ids = Zeros<int32_t, 2>({2, 2}, GetStream());
    const Array<uint8_t> outlined = Zeros<uint8_t>({1}, GetStream());
    const Array<Vec4ub, 2> colors = Zeros<Vec4ub, 2>({2, 2}, GetStream());

    EXPECT_THROW(
        image::OutlineIds(ids, outlined, colors, GetStream(), {}, image::VisibleIds{ids, {1, 0}}),
        ArgumentError
    );
}

TEST_F(IMAGE_outline, rejects_an_outline_without_width)
{
    const Array<int32_t, 2> ids = Zeros<int32_t, 2>({2, 2}, GetStream());
    const Array<uint8_t> outlined = Zeros<uint8_t>({1}, GetStream());
    const Array<Vec4ub, 2> colors = Zeros<Vec4ub, 2>({2, 2}, GetStream());

    EXPECT_THROW(
        image::OutlineIds(ids, outlined, colors, GetStream(), {{1.0f, 0.0f, 0.0f}, 0}),
        ArgumentError
    );
}

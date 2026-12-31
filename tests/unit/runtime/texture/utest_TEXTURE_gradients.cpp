// SPDX-License-Identifier: BSD-3-Clause

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <string>
#include <vector>

#include <gtest/gtest.h>

#include "TextureTest.h"
#include "chrono_compute/runtime/array/Array.h"
#include "chrono_compute/runtime/device/TypedKernel.h"
#include "chrono_compute/runtime/texture/Texture.h"
#include "support/DeviceTest.h"
#include "utest_TEXTURE_gradients_kernels.h"

using namespace chrono_compute;

using TEXTURE_gradients = TextureModeTest;

namespace {

struct GradientRows {
    int32_t inputs;
    std::vector<float> values;

    int32_t CountColumns() const
    {
        return inputs + 1;
    }

    float Read(size_t row, int32_t column) const
    {
        return values[row * static_cast<size_t>(CountColumns()) + static_cast<size_t>(column)];
    }
};

template <typename Kernel, typename Kind>
GradientRows Differentiate(
    const Kernel& kernel,
    const Kind& texture,
    const std::vector<float>& queries,
    int32_t inputs,
    const Stream& stream
)
{
    const Array<float, 2> rows = UploadRows(queries, inputs, stream);
    const int32_t count = rows.GetShape()[0];
    const Array<float, 2> results = Zeros<float, 2>({count, inputs + 1}, stream);
    Launch(kernel, {static_cast<uint32_t>(count), 1, 1}, {texture, rows, results}, stream);
    return {inputs, results.List(stream)};
}

std::vector<float> ListSmoothTexels(size_t count)
{
    constexpr int32_t pattern_period = 17;
    std::vector<float> texels;
    for (size_t index = 0; index < count; ++index)
        texels.push_back(
            static_cast<float>(static_cast<int32_t>(index * 7) % pattern_period) / pattern_period
        );
    return texels;
}

template <typename Kernel, typename Kind>
void ExpectFiniteDifferences(
    const Kernel& kernel,
    const Kind& texture,
    const std::vector<float>& queries,
    int32_t inputs,
    float step,
    const Stream& stream
)
{
    constexpr float tolerance = 2e-3f;
    const GradientRows gradients = Differentiate(kernel, texture, queries, inputs, stream);
    const size_t count = queries.size() / static_cast<size_t>(inputs);

    for (int32_t input = 0; input < inputs; ++input)
    {
        std::vector<float> ahead = queries;
        std::vector<float> behind = queries;
        for (size_t row = 0; row < count; ++row)
        {
            ahead[row * inputs + input] += step;
            behind[row * inputs + input] -= step;
        }
        const GradientRows after = Differentiate(kernel, texture, ahead, inputs, stream);
        const GradientRows before = Differentiate(kernel, texture, behind, inputs, stream);

        for (size_t row = 0; row < count; ++row)
        {
            const float finite_difference =
                (after.Read(row, inputs) - before.Read(row, inputs)) / (2 * step);
            EXPECT_NEAR(
                gradients.Read(row, input),
                finite_difference,
                tolerance * std::max(1.0f, std::abs(finite_difference))
            ) << "query "
              << row << " input " << input;
        }
    }
}

TextureSampling DescribeWrappedTexelSpace(TextureMode mode)
{
    TextureSampling sampling;
    sampling.mode = mode;
    sampling.normalized_coords = false;
    sampling.address_modes.fill(TextureAddressMode::Wrap);
    return sampling;
}

}  // namespace

TEST_P(TEXTURE_gradients, match_finite_differences_in_images)
{
    constexpr int32_t side = 4;
    constexpr float normalized_step = 2.5e-3f;
    constexpr float texel_step = 1e-2f;
    const Stream stream = GetStream();
    const Array<float, 3> texels = UploadVolume(
        ListSmoothTexels(side * side * texel_channels), {side, side, texel_channels}, stream
    );
    const TextureAllocation full_chain = {0};
    const Texture2D normalized(texels, stream, full_chain, DescribeMode());
    const Texture2D wrapped(texels, stream, full_chain, DescribeWrappedTexelSpace(GetParam()));

    ExpectFiniteDifferences(
        texture_gradient_test::DifferentiateImage,
        normalized,
        {0.4f, 0.58f, 0.6f, 0.13f, 0.87f, 1.3f, 0.71f, 0.29f, 2.5f},
        3,
        normalized_step,
        stream
    );
    ExpectFiniteDifferences(
        texture_gradient_test::DifferentiateImage,
        wrapped,
        {5.3f, -0.7f, 0.4f, 2.2f, 1.6f, 1.4f},
        3,
        texel_step,
        stream
    );
}

TEST_P(TEXTURE_gradients, match_finite_differences_in_lines_and_volumes)
{
    constexpr int32_t line_width = 8;
    constexpr int32_t side = 4;
    constexpr float step = 2.5e-3f;
    const Stream stream = GetStream();
    const TextureAllocation full_chain = {0};
    const Texture1D line(
        UploadRows(ListSmoothTexels(line_width * texel_channels), texel_channels, stream),
        stream,
        full_chain,
        DescribeMode()
    );
    Array<float, 4> volume_texels = Zeros<float, 4>({side, side, side, texel_channels}, stream);
    volume_texels.Assign(ListSmoothTexels(side * side * side * texel_channels), stream);
    const Texture3D volume(volume_texels, stream, full_chain, DescribeMode());

    ExpectFiniteDifferences(
        texture_gradient_test::DifferentiateLine, line, {0.33f, 0.7f, 0.81f, 1.6f}, 2, step, stream
    );
    ExpectFiniteDifferences(
        texture_gradient_test::DifferentiateVolume,
        volume,
        {0.4f, 0.58f, 0.3f, 0.6f, 0.7f, 0.2f, 0.65f, 1.2f},
        4,
        step,
        stream
    );
}

TEST_P(TEXTURE_gradients, match_exact_gradients_when_sampling_through_the_filter_unit)
{
    constexpr int32_t side = 4;
    const Stream stream = GetStream();
    const Texture2D texture(
        UploadVolume(
            ListSmoothTexels(side * side * texel_channels), {side, side, texel_channels}, stream
        ),
        stream,
        {0},
        DescribeMode()
    );
    const std::vector<float> queries = {0.4f, 0.58f, 0.6f, 0.71f, 0.29f, 1.7f};

    const GradientRows filtered = Differentiate(
        texture_gradient_test::DifferentiateFilteredImage, texture, queries, 3, stream
    );
    const GradientRows exact =
        Differentiate(texture_gradient_test::DifferentiateImage, texture, queries, 3, stream);

    for (size_t row = 0; row < 2; ++row)
        for (int32_t column = 0; column < exact.inputs; ++column)
            EXPECT_EQ(filtered.Read(row, column), exact.Read(row, column))
                << "query " << row << " column " << column;
}

TEST_P(TEXTURE_gradients, stop_at_closest_filters)
{
    constexpr int32_t side = 4;
    const Stream stream = GetStream();
    TextureSampling closest = DescribeMode();
    closest.filter_mode = TextureFilterMode::Closest;
    closest.mip_filter_mode = TextureFilterMode::Closest;
    const Texture2D texture(
        UploadVolume(
            ListSmoothTexels(side * side * texel_channels), {side, side, texel_channels}, stream
        ),
        stream,
        {0},
        closest
    );

    const GradientRows gradients = Differentiate(
        texture_gradient_test::DifferentiateImage,
        texture,
        {0.4f, 0.58f, 0.6f, 0.13f, 0.87f, 1.3f},
        3,
        stream
    );

    for (size_t row = 0; row < 2; ++row)
        for (int32_t column = 0; column < gradients.inputs; ++column)
            EXPECT_EQ(gradients.Read(row, column), 0.0f) << "query " << row << " column " << column;
}

TEST_P(TEXTURE_gradients, repeat_the_same_bits)
{
    constexpr int32_t side = 4;
    const Stream stream = GetStream();
    const Texture2D texture(
        UploadVolume(
            ListSmoothTexels(side * side * texel_channels), {side, side, texel_channels}, stream
        ),
        stream,
        {0},
        DescribeMode()
    );
    const std::vector<float> queries = {0.4f, 0.58f, 0.6f, 0.71f, 0.29f, 1.7f};

    const GradientRows first =
        Differentiate(texture_gradient_test::DifferentiateImage, texture, queries, 3, stream);
    const GradientRows second =
        Differentiate(texture_gradient_test::DifferentiateImage, texture, queries, 3, stream);

    EXPECT_EQ(first.values, second.values);
}

INSTANTIATE_TEST_SUITE_P(
    each_mode,
    TEXTURE_gradients,
    testing::Values(TextureMode::Hardware, TextureMode::Software),
    NameModeParameter
);

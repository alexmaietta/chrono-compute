// SPDX-License-Identifier: BSD-3-Clause

#include <cstdint>
#include <optional>
#include <vector>

#include <gtest/gtest.h>

#include "chrono_compute/runtime/array/Array.h"
#include "chrono_compute/runtime/core/Error.h"
#include "chrono_compute/runtime/graphics/GraphicsPipeline.h"
#include "chrono_compute/runtime/graphics/RenderPass.h"
#include "chrono_compute/runtime/texture/Texture.h"
#include "support/DeviceTest.h"
#include "utest_GRAPHICS_render_pass_kernels.h"

using namespace chrono_compute;
using graphics::GraphicsPipeline;

namespace {

constexpr uint32_t width = 3;
constexpr TextureFormat target_format = TextureFormat::Rgba8Unorm;
constexpr Vec4 black = {0.0f, 0.0f, 0.0f, 1.0f};
constexpr Vec4 red = {1.0f, 0.0f, 0.0f, 1.0f};
constexpr Vec4 green = {0.0f, 1.0f, 0.0f, 1.0f};
constexpr uint32_t triangle = 3;

}  // namespace

class GRAPHICS_render_pass : public DeviceTest {
  protected:
    void SetUp() override
    {
        try
        {
            m_stream.emplace(GetDevice(), StreamOptions{QueueKind::Graphics});
        }
        catch (const UnsupportedError&)
        {
            GTEST_SKIP() << "Needs a graphics queue";
        }
    }

    static Texture CreateTarget()
    {
        const TextureUsage usage = TextureUsage::RenderTarget | TextureUsage::CopySource;
        return Texture(
            GetDevice(), {TextureDimension::Texture2D, width, 1, 1, 1, 1, target_format, usage}
        );
    }

    std::vector<uint8_t> ReadPixels(const Texture& target) const
    {
        const Array<uint8_t, 3> pixels = Zeros<uint8_t, 3>({1, width, 4}, *m_stream);
        target.CopyTo(pixels, *m_stream);
        return pixels.List(*m_stream);
    }

    std::optional<Stream> m_stream;
};

TEST_F(GRAPHICS_render_pass, keeps_the_parameters_of_every_draw)
{
    const GraphicsPipeline pipeline(
        GetDevice(), render_pass_test::PlaceColor, render_pass_test::ShadeColor, {target_format}
    );
    const Texture target = CreateTarget();
    graphics::RenderPass pass(target, black);
    for (const Vec4& color : {red, green})
    {
        const uint32_t column = color == red ? 0 : 2;
        pass.Draw(
            pipeline,
            render_pass_test::PlaceColorParameters{color},
            triangle,
            PixelRect{column, 0, 1, 1}
        );
    }

    pass.Render(*m_stream);

    const std::vector<uint8_t> expected = {255, 0, 0, 255, 0, 0, 0, 255, 0, 255, 0, 255};
    EXPECT_EQ(ReadPixels(target), expected);
}

TEST_F(GRAPHICS_render_pass, keeps_earlier_pixels_without_a_clear_color)
{
    const Texture target = CreateTarget();

    graphics::RenderPass(target, red).Render(*m_stream);
    graphics::RenderPass(target).Render(*m_stream);

    const std::vector<uint8_t> expected = {255, 0, 0, 255, 255, 0, 0, 255, 255, 0, 0, 255};
    EXPECT_EQ(ReadPixels(target), expected);
}

TEST_F(GRAPHICS_render_pass, samples_a_texture_by_its_handle)
{
    const Array<uint8_t, 3> texels(std::vector<uint8_t>{0, 255, 0, 255}, {1, 1, 4}, *m_stream);
    const Texture2D image(texels, *m_stream);
    const GraphicsPipeline pipeline(
        GetDevice(), render_pass_test::PlaceImage, render_pass_test::ShadeImage, {target_format}
    );
    const Texture target = CreateTarget();
    graphics::RenderPass pass(target, black);
    pass.Draw(pipeline, render_pass_test::PlaceImageParameters{image.GetSampledHandle()}, triangle);

    pass.Render(*m_stream);

    const std::vector<uint8_t> expected = {0, 255, 0, 255, 0, 255, 0, 255, 0, 255, 0, 255};
    EXPECT_EQ(ReadPixels(target), expected);
}

TEST_F(GRAPHICS_render_pass, refuses_shaders_with_different_parameters)
{
    EXPECT_THROW(
        GraphicsPipeline(
            GetDevice(), render_pass_test::PlaceColor, render_pass_test::ShadeImage, {target_format}
        ),
        ArgumentError
    );
}

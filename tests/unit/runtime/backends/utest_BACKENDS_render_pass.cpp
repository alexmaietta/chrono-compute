// SPDX-License-Identifier: BSD-3-Clause

#include <array>
#include <cstdint>
#include <memory>
#include <optional>
#include <vector>

#include <gtest/gtest.h>

#include "chrono_compute/runtime/array/Array.h"
#include "chrono_compute/runtime/backends/IDevice.h"
#include "chrono_compute/runtime/core/Error.h"
#include "chrono_compute/runtime/device/TypedKernel.h"
#include "support/DeviceTest.h"
#include "utest_BACKENDS_render_pass_kernels.h"

using namespace chrono_compute;

namespace {

using Pixel = std::array<uint8_t, 4>;

constexpr uint32_t width = 4;
constexpr uint32_t height = 2;
constexpr Pixel black = {0, 0, 0, 255};
constexpr Pixel red = {255, 0, 0, 255};
constexpr Pixel green = {0, 255, 0, 255};
constexpr std::array<float, 4> clear_to_black = {0.0f, 0.0f, 0.0f, 1.0f};
constexpr Vec4 draw_red = {1.0f, 0.0f, 0.0f, 1.0f};
constexpr Vec4 draw_green = {0.0f, 1.0f, 0.0f, 1.0f};

struct Rectangle {
    Array<Vec2> corners;
    Array<int32_t> indices;
};

}  // namespace

class BACKENDS_render_pass : public DeviceTest {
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
        m_target = CreateTarget(TextureFormat::Rgba8Unorm);
        m_opaque = CreatePipeline(BlendMode::Opaque);
    }

    const Stream& GetGraphicsStream() const
    {
        return *m_stream;
    }

    static std::unique_ptr<ITexture> CreateTarget(TextureFormat format)
    {
        const TextureUsage usage = TextureUsage::RenderTarget | TextureUsage::CopySource;
        return GetDevice().GetBackend().CreateTexture(
            {TextureDimension::Texture2D, width, height, 1, 1, 1, format, usage}
        );
    }

    static std::unique_ptr<IGraphicsPipeline> CreatePipeline(BlendMode blend_mode)
    {
        return GetDevice().GetBackend().CreateGraphicsPipeline(
            {render_pass_test::PlaceCorner.code,
             render_pass_test::FillColor.code,
             TextureFormat::Rgba8Unorm,
             blend_mode}
        );
    }

    Rectangle MakeRectangle(const Vec2& low, const Vec2& high) const
    {
        const std::vector<Vec2> corners = {low, {high.x, low.y}, high, {low.x, high.y}};
        return {Array<Vec2>(corners, *m_stream), Array<int32_t>({0, 1, 2, 0, 2, 3}, *m_stream)};
    }

    Rectangle MakeUpperHalf() const
    {
        return MakeRectangle({-1.0f, 0.0f}, {1.0f, 1.0f});
    }

    void Render(
        const std::optional<std::array<float, 4>>& clear_color,
        const Rectangle& rectangle,
        const Vec4& color,
        const std::optional<PixelRect>& scissor = std::nullopt
    )
    {
        Render(*m_opaque, clear_color, rectangle, color, scissor);
    }

    void Render(
        const IGraphicsPipeline& pipeline,
        const std::optional<std::array<float, 4>>& clear_color,
        const Rectangle& rectangle,
        const Vec4& color,
        const std::optional<PixelRect>& scissor = std::nullopt
    )
    {
        const render_pass_test::FillColorParameters parameters = {
            rectangle.corners, rectangle.indices, color
        };
        const uint32_t index_count = static_cast<uint32_t>(rectangle.indices.GetSize());
        m_stream->GetCommandList()->Render(
            {*m_target,
             clear_color,
             {{pipeline, &parameters, sizeof(parameters), index_count, scissor}}}
        );
    }

    std::vector<Pixel> ReadPixels() const
    {
        const Array<uint32_t> texels = Zeros<uint32_t>({width * height}, *m_stream);
        IBuffer& buffer = texels.GetBuffer().GetBackend();
        const TextureRegion region = DescribeLevelRegion(m_target->GetDesc(), 0);
        m_stream->GetCommandList()->CopyTextureToBuffer({*m_target, region, buffer, 0});

        std::vector<Pixel> pixels;
        for (const uint32_t texel : texels.List(*m_stream))
            pixels.push_back(
                {static_cast<uint8_t>(texel),
                 static_cast<uint8_t>(texel >> 8),
                 static_cast<uint8_t>(texel >> 16),
                 static_cast<uint8_t>(texel >> 24)}
            );
        return pixels;
    }

    std::optional<Stream> m_stream;
    std::unique_ptr<ITexture> m_target;
    std::unique_ptr<IGraphicsPipeline> m_opaque;
};

TEST_F(BACKENDS_render_pass, draws_positive_heights_into_the_first_rows)
{
    Render(clear_to_black, MakeUpperHalf(), draw_red);

    const std::vector<Pixel> expected = {red, red, red, red, black, black, black, black};
    EXPECT_EQ(ReadPixels(), expected);
}

TEST_F(BACKENDS_render_pass, clips_a_draw_to_its_scissor)
{
    const Rectangle everything = MakeRectangle({-1.0f, -1.0f}, {1.0f, 1.0f});
    Render(clear_to_black, everything, draw_red, PixelRect{1, 0, 2, 1});

    const std::vector<Pixel> expected = {black, red, red, black, black, black, black, black};
    EXPECT_EQ(ReadPixels(), expected);
}

TEST_F(BACKENDS_render_pass, keeps_earlier_pixels_without_a_clear_color)
{
    Render(clear_to_black, MakeUpperHalf(), draw_red);
    Render(std::nullopt, MakeRectangle({-1.0f, -1.0f}, {0.0f, 0.0f}), draw_green);

    const std::vector<Pixel> expected = {red, red, red, red, green, green, black, black};
    EXPECT_EQ(ReadPixels(), expected);
}

TEST_F(BACKENDS_render_pass, blends_by_alpha)
{
    const std::unique_ptr<IGraphicsPipeline> blended = CreatePipeline(BlendMode::Alpha);
    const Vec4 faint_red = {1.0f, 0.0f, 0.0f, 0.2f};
    Render(*blended, std::array<float, 4>{0.0f, 1.0f, 0.0f, 0.0f}, MakeUpperHalf(), faint_red);

    const std::vector<Pixel> pixels = ReadPixels();
    EXPECT_EQ(pixels.front(), (Pixel{51, 204, 0, 51}));
    EXPECT_EQ(pixels.back(), (Pixel{0, 255, 0, 0}));
}

TEST_F(BACKENDS_render_pass, draws_what_a_kernel_wrote_just_before)
{
    const Rectangle below = MakeRectangle({-1.0f, -1.0f}, {1.0f, 0.0f});
    const uint32_t corner_count = static_cast<uint32_t>(below.corners.GetSize());
    Launch(
        render_pass_test::MoveCorners,
        {corner_count, 1, 1},
        {below.corners, {0.0f, 1.0f}},
        GetGraphicsStream()
    );
    Render(clear_to_black, below, draw_red);

    const std::vector<Pixel> expected = {red, red, red, red, black, black, black, black};
    EXPECT_EQ(ReadPixels(), expected);
}

TEST_F(BACKENDS_render_pass, refuses_draws_that_do_not_fit_the_pass)
{
    const std::unique_ptr<ITexture> floats = CreateTarget(TextureFormat::Rgba32Float);
    const render_pass_test::FillColorParameters parameters = {};
    const Draw whole = {*m_opaque, &parameters, sizeof(parameters), 3};
    const Draw cut_short = {*m_opaque, &parameters, sizeof(parameters) - 4, 3};
    const Draw outside = {*m_opaque, &parameters, sizeof(parameters), 3, PixelRect{3, 0, 2, 1}};

    const LockedCommandList commands = GetGraphicsStream().GetCommandList();
    EXPECT_THROW(commands->Render({*floats, std::nullopt, {whole}}), ArgumentError);
    EXPECT_THROW(commands->Render({*m_target, std::nullopt, {cut_short}}), ArgumentError);
    EXPECT_THROW(commands->Render({*m_target, std::nullopt, {outside}}), ArgumentError);
}

TEST_F(BACKENDS_render_pass, needs_a_graphics_queue_and_a_render_target)
{
    IDevice& backend = GetDevice().GetBackend();
    const std::unique_ptr<ICommandList> compute =
        backend.CreateCommandList(QueueKind::Compute, CommandListUsage::Once);
    const std::unique_ptr<ITexture> sampled = backend.CreateTexture(
        {TextureDimension::Texture2D,
         width,
         height,
         1,
         1,
         1,
         TextureFormat::Rgba8Unorm,
         TextureUsage::Sampled}
    );

    EXPECT_THROW(compute->Render({*m_target, clear_to_black, {}}), UnsupportedError);
    EXPECT_THROW(
        GetGraphicsStream().GetCommandList()->Render({*sampled, clear_to_black, {}}), ArgumentError
    );
}

// SPDX-License-Identifier: BSD-3-Clause

#include <algorithm>
#include <cstdint>
#include <memory>
#include <optional>
#include <vector>

#include <gtest/gtest.h>

#include "chrono_compute/runtime/array/Array.h"
#include "chrono_compute/runtime/core/Error.h"
#include "chrono_compute/runtime/display/Swapchain.h"
#include "chrono_compute/runtime/texture/Texture.h"
#include "support/DeviceTest.h"
#include "support/Environment.h"

using namespace chrono_compute;
using namespace chrono_compute::display;

namespace {

constexpr int32_t width = 64;
constexpr int32_t height = 48;

std::optional<Swapchain> TryCreateHeadlessSwapchain(const Device& device)
{
    try
    {
        return Swapchain(device, HeadlessSurface{}, {width, height});
    }
    catch (const UnsupportedError&)
    {
        return std::nullopt;
    }
}

class ScopedStallLimit {
  public:
    explicit ScopedStallLimit(const char* seconds)
    {
        SetEnvironment(variable, seconds);
    }

    ~ScopedStallLimit()
    {
        ClearEnvironment(variable);
    }

    ScopedStallLimit(const ScopedStallLimit&) = delete;
    ScopedStallLimit& operator=(const ScopedStallLimit&) = delete;

  private:
    static constexpr const char* variable = "CHRONO_COMPUTE_GPU_STALL_SECONDS";
};

}  // namespace

using DISPLAY_swapchain = DeviceTest;

TEST_F(DISPLAY_swapchain, presents_more_frames_than_it_has_images)
{
    const std::optional<Swapchain> swapchain = TryCreateHeadlessSwapchain(GetDevice());
    if (!swapchain)
        GTEST_SKIP() << "Needs a headless surface";

    constexpr int frame_count = 8;
    const Stream render(GetDevice());
    for (int frame = 0; frame < frame_count; ++frame)
    {
        const Array<uint8_t, 3> pixels =
            Full<uint8_t, 3>({height, width, 4}, static_cast<uint8_t>(frame), render);
        swapchain->Present(pixels, render);
    }
    GetDevice().Synchronize();

    EXPECT_EQ(swapchain->GetWidth(), static_cast<uint32_t>(width));
    EXPECT_EQ(swapchain->GetHeight(), static_cast<uint32_t>(height));
}

TEST_F(DISPLAY_swapchain, scales_float_pixels_of_another_size)
{
    const std::optional<Swapchain> swapchain = TryCreateHeadlessSwapchain(GetDevice());
    if (!swapchain)
        GTEST_SKIP() << "Needs a headless surface";

    const Stream render(GetDevice());
    const Array<float, 3> pixels = Full<float, 3>({height / 2, width * 2, 4}, 0.5f, render);
    swapchain->Present(pixels, render);
    GetDevice().Synchronize();
}

TEST_F(DISPLAY_swapchain, follows_a_resize_on_the_next_present)
{
    const std::optional<Swapchain> swapchain = TryCreateHeadlessSwapchain(GetDevice());
    if (!swapchain)
        GTEST_SKIP() << "Needs a headless surface";

    const Stream render(GetDevice());
    const Array<uint8_t, 3> pixels = Zeros<uint8_t, 3>({height, width, 4}, render);
    swapchain->Resize(width / 2, height / 2);
    swapchain->Present(pixels, render);
    GetDevice().Synchronize();

    EXPECT_EQ(swapchain->GetWidth(), static_cast<uint32_t>(width / 2));
    EXPECT_EQ(swapchain->GetHeight(), static_cast<uint32_t>(height / 2));
}

TEST_F(DISPLAY_swapchain, presents_in_every_color_space_the_window_offers)
{
    const std::optional<Swapchain> swapchain = TryCreateHeadlessSwapchain(GetDevice());
    if (!swapchain)
        GTEST_SKIP() << "Needs a headless surface";

    EXPECT_EQ(swapchain->GetColorSpace(), ColorSpace::Srgb);

    const Stream render(GetDevice());
    const Array<float, 3> pixels = Full<float, 3>({height, width, 4}, 0.5f, render);
    const std::vector<ColorSpace> offered = swapchain->ListColorSpaces();
    for (const ColorSpace color_space : {ColorSpace::Hdr10, ColorSpace::ScRgb, ColorSpace::Srgb})
    {
        const bool is_offered =
            std::find(offered.begin(), offered.end(), color_space) != offered.end();
        if (!is_offered)
        {
            EXPECT_THROW(swapchain->SetColorSpace(color_space), UnsupportedError);
            continue;
        }

        swapchain->SetColorSpace(color_space);
        swapchain->Present(pixels, render);
        EXPECT_EQ(swapchain->GetColorSpace(), color_space);
    }
    GetDevice().Synchronize();
}

TEST_F(DISPLAY_swapchain, skips_frames_while_the_window_takes_no_images)
{
    IDevice& backend = GetDevice().GetBackend();
    if (!TryCreateHeadlessSwapchain(GetDevice()))
        GTEST_SKIP() << "Needs a headless surface";

    const std::unique_ptr<IQueue> queue =
        backend.CreateQueue({QueueKind::Compute, 0, QueueAccess::Shared});
    const std::unique_ptr<ISwapchain> swapchain =
        backend.CreateSwapchain({HeadlessSurface{}, width, height, PresentMode::Fifo});

    constexpr int more_than_the_images = 6;
    for (int frame = 0; frame < more_than_the_images; ++frame)
        EXPECT_NO_THROW(swapchain->Acquire(*queue));
}

TEST_F(DISPLAY_swapchain, reports_a_queue_that_never_goes_idle_as_lost)
{
    if (!TryCreateHeadlessSwapchain(GetDevice()))
        GTEST_SKIP() << "Needs a headless surface";

    IDevice& backend = GetDevice().GetBackend();
    const QueueDesc shared = {QueueKind::Compute, 0, QueueAccess::Shared};
    const std::unique_ptr<IQueue> queue = backend.CreateQueue(shared);
    const std::unique_ptr<ISwapchain> swapchain =
        backend.CreateSwapchain({HeadlessSurface{}, width, height, PresentMode::Fifo});
    swapchain->Acquire(*queue);

    const std::unique_ptr<IFence> never_reached = backend.CreateFence();
    const std::unique_ptr<IFence> finished = backend.CreateFence();
    const std::unique_ptr<ICommandList> commands =
        backend.CreateCommandList(QueueKind::Compute, CommandListUsage::Once);
    queue->Wait(*never_reached, 1);
    queue->Submit(*commands, *finished, 1);

    {
        const ScopedStallLimit limit("0.05");
        swapchain->Resize(width / 2, height / 2);
        EXPECT_THROW(swapchain->Acquire(*queue), DeviceLostError);
    }

    never_reached->Signal(1);
    finished->Wait(1);
}

TEST_F(DISPLAY_swapchain, rejects_pixels_that_are_not_an_rgba_image)
{
    const std::optional<Swapchain> swapchain = TryCreateHeadlessSwapchain(GetDevice());
    if (!swapchain)
        GTEST_SKIP() << "Needs a headless surface";

    const Stream render(GetDevice());
    const Array<uint8_t, 3> rgb = Zeros<uint8_t, 3>({height, width, 3}, render);
    const Array<int32_t, 3> integers = Zeros<int32_t, 3>({height, width, 4}, render);

    EXPECT_THROW(swapchain->Present(rgb, render), ArgumentError);
    EXPECT_THROW(swapchain->Present(integers, render), ArgumentError);
}

TEST_F(DISPLAY_swapchain, presents_textures_in_both_storage_modes)
{
    const std::optional<Swapchain> swapchain = TryCreateHeadlessSwapchain(GetDevice());
    if (!swapchain)
        GTEST_SKIP() << "Needs a headless surface";

    const Stream render(GetDevice());
    for (const TextureMode mode : {TextureMode::Hardware, TextureMode::Software})
    {
        TextureSampling sampling;
        sampling.mode = mode;
        const Texture2D color(render, {width, height, 1, 4, ScalarType::UInt8}, sampling);
        const Texture2D gray(render, {width / 2, height * 2, 1, 1, ScalarType::Float32}, sampling);

        swapchain->Present(color, render);
        swapchain->Present(gray, render);
    }
    GetDevice().Synchronize();
}

TEST_F(DISPLAY_swapchain, presents_compressed_textures)
{
    const std::optional<Swapchain> swapchain = TryCreateHeadlessSwapchain(GetDevice());
    if (!swapchain)
        GTEST_SKIP() << "Needs a headless surface";

    const Stream render(GetDevice());
    const TextureAllocation compressed = {1, false, TextureFormat::Bc7RgbaUnorm};
    const Texture2D blocks(render, {width, height, 1, 1, ScalarType::Float32, compressed});

    swapchain->Present(blocks, render);
    GetDevice().Synchronize();
}

TEST_F(DISPLAY_swapchain, rejects_textures_that_are_not_color_images)
{
    const std::optional<Swapchain> swapchain = TryCreateHeadlessSwapchain(GetDevice());
    if (!swapchain)
        GTEST_SKIP() << "Needs a headless surface";

    const Stream render(GetDevice());
    const Texture2D integers(render, {width, height, 1, 1, ScalarType::UInt32});

    EXPECT_THROW(swapchain->Present(integers, render), ArgumentError);
}

TEST_F(DISPLAY_swapchain, presents_what_its_own_stream_drew)
{
    if (!TryCreateHeadlessSwapchain(GetDevice()))
        GTEST_SKIP() << "Needs a headless surface";

    const Stream stream(GetDevice(), {QueueKind::Graphics});
    const Swapchain swapchain(stream, HeadlessSurface{}, {width, height});
    const Texture2D color(stream, {width, height, 1, 4, ScalarType::UInt8});
    const Texture3D volume(stream, {width, height, 2, 4, ScalarType::UInt8});

    swapchain.Present(color, stream);
    stream.Synchronize();

    EXPECT_THROW(swapchain.Present(volume, stream), ArgumentError);
}

TEST_F(DISPLAY_swapchain, finishes_reading_before_later_work_on_the_presented_stream)
{
    if (!TryCreateHeadlessSwapchain(GetDevice()))
        GTEST_SKIP() << "Needs a headless surface";

    const Stream render(GetDevice());
    const Stream display(GetDevice(), {QueueKind::Graphics});
    const Swapchain swapchain(display, HeadlessSurface{}, {width, height});
    Array<uint8_t, 3> pixels = Zeros<uint8_t, 3>({height, width, 4}, render);
    Array<int32_t> backlog = Zeros<int32_t>({1 << 24}, display);
    for (int32_t value = 0; value < 8; ++value)
        backlog.Fill(value, display);

    swapchain.Present(pixels, render);
    pixels.Fill(uint8_t{255}, render);
    render.Synchronize();

    EXPECT_TRUE(display.IsComplete());
}

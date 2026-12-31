// SPDX-License-Identifier: BSD-3-Clause

#include "chrono_compute/runtime/display/Swapchain.h"

#include <vector>

#include "chrono_compute/runtime/core/Error.h"
#include "chrono_compute/runtime/types/DataType.h"

namespace chrono_compute::display {

namespace {

constexpr int32_t channel_count = 4;

TextureFormat DescribeTextureFormat(ScalarType scalar_type)
{
    switch (scalar_type)
    {
    case ScalarType::UInt8:
        return TextureFormat::Rgba8Unorm;
    case ScalarType::Float32:
        return TextureFormat::Rgba32Float;
    default:
        throw ArgumentError("Presented pixels are uint8 or float32");
    }
}

std::vector<int32_t> DescribePixelShape(const AnyArray& pixels)
{
    std::vector<int32_t> shape = pixels.GetShape();
    const int32_t components = pixels.GetDtype().GetComponentCount();
    if (components > 1)
        shape.push_back(components);
    return shape;
}

PresentPixels DescribePixels(const AnyArray& pixels)
{
    const std::vector<int32_t> shape = DescribePixelShape(pixels);
    const bool is_rgba_image = shape.size() == 3 && shape[2] == channel_count;
    if (!is_rgba_image)
        throw ArgumentError("Presented pixels are shaped (height, width, 4)");
    if (!pixels.IsContiguous())
        throw ArgumentError("Presented pixels must be contiguous");

    return {
        pixels.GetBuffer().GetBackend(),
        pixels.GetOffset(),
        static_cast<uint32_t>(shape[1]),
        static_cast<uint32_t>(shape[0]),
        DescribeTextureFormat(pixels.GetDtype().scalar_type)
    };
}

}  // namespace

Swapchain::Swapchain(
    const Device& device,
    const NativeSurface& surface,
    const SwapchainOptions& options
)
    : Swapchain(Stream(device, {QueueKind::Graphics, 0}), surface, options)
{
}

Swapchain::Swapchain(
    const Stream& stream,
    const NativeSurface& surface,
    const SwapchainOptions& options
)
    : m_stream(stream),
      m_swapchain(stream.GetDevice().GetBackend().CreateSwapchain(
          {surface, options.width, options.height, options.present_mode}
      ))
{
}

const Device& Swapchain::GetDevice() const
{
    return m_stream.GetDevice();
}

uint32_t Swapchain::GetWidth() const
{
    return m_swapchain->GetWidth();
}

uint32_t Swapchain::GetHeight() const
{
    return m_swapchain->GetHeight();
}

ColorSpace Swapchain::GetColorSpace() const
{
    return m_swapchain->GetColorSpace();
}

std::vector<ColorSpace> Swapchain::ListColorSpaces() const
{
    return m_swapchain->ListColorSpaces();
}

void Swapchain::SetColorSpace(ColorSpace color_space) const
{
    m_swapchain->SetColorSpace(color_space);
}

void Swapchain::Resize(uint32_t width, uint32_t height) const
{
    m_swapchain->Resize(width, height);
}

void Swapchain::Present(const AnyArray& pixels, const Stream& stream) const
{
    RequireSameDevice(GetDevice(), pixels.GetDevice());
    RequireSameDevice(GetDevice(), stream.GetDevice());
    Show(DescribePixels(pixels), stream);
}

void Swapchain::Present(const Texture& texture, const Stream& stream) const
{
    RequireSameDevice(GetDevice(), texture.GetDevice());
    RequireSameDevice(GetDevice(), stream.GetDevice());
    if (texture.GetDimension() != TextureDimension::Texture2D)
        throw ArgumentError("A window shows 2D textures");

    if (texture.GetMode() == TextureMode::Software)
    {
        std::vector<int32_t> shape = {
            static_cast<int32_t>(texture.GetHeight()), static_cast<int32_t>(texture.GetWidth())
        };
        if (texture.GetNumChannels() > 1)
            shape.push_back(texture.GetNumChannels());
        const AnyArray pixels = Empty(shape, texture.GetDtype(), GetDevice());
        texture.CopyTo(pixels, stream);

        const PresentPixels source = {
            pixels.GetBuffer().GetBackend(),
            pixels.GetOffset(),
            texture.GetWidth(),
            texture.GetHeight(),
            texture.GetFormat()
        };
        Show(source, stream);
        return;
    }

    Show(PresentTexture{texture.GetBackend()}, stream);
}

void Swapchain::Show(const PresentSource& source, const Stream& stream) const
{
    m_stream.WaitStream(stream);
    m_stream.Present(*m_swapchain, source);
    stream.WaitStream(m_stream);
}

}  // namespace chrono_compute::display

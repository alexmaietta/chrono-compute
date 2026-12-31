// SPDX-License-Identifier: BSD-3-Clause

#include "chrono_compute/runtime/backends/metal/MetalSwapchain.h"

#include <utility>
#include <variant>

#include "SwapchainFrame_kernels.h"
#include "chrono_compute/runtime/backends/metal/MetalQueue.h"
#include "chrono_compute/runtime/backends/metal/MetalTextureHandles.h"
#include "chrono_compute/runtime/core/Error.h"

namespace chrono_compute {

namespace {

constexpr MTL::PixelFormat layer_format = MTL::PixelFormatBGRA8Unorm;

NS::SharedPtr<CA::MetalLayer> FindLayer(const display::NativeSurface& surface)
{
    if (std::holds_alternative<display::HeadlessSurface>(surface))
        return NS::RetainPtr(CA::MetalLayer::layer());

    const auto* native = std::get_if<display::MetalLayerSurface>(&surface);
    if (!native || !native->layer)
        throw UnsupportedError("Metal devices show frames through a Metal layer");
    return NS::RetainPtr(static_cast<CA::MetalLayer*>(native->layer));
}

CGSize MakeSize(uint32_t width, uint32_t height)
{
    return {static_cast<CGFloat>(width), static_cast<CGFloat>(height)};
}

NS::SharedPtr<CA::MetalLayer> PrepareLayer(const MetalContext& context, const SwapchainDesc& desc)
{
    const MetalPool pool;
    NS::SharedPtr<CA::MetalLayer> layer = FindLayer(desc.surface);
    layer->setDevice(&context.GetDevice());
    layer->setPixelFormat(layer_format);
    layer->setFramebufferOnly(true);
    layer->setDisplaySyncEnabled(desc.present_mode == display::PresentMode::Fifo);
    layer->setDrawableSize(MakeSize(desc.width, desc.height));
    return layer;
}

}  // namespace

MetalSwapchain::MetalSwapchain(
    std::shared_ptr<const MetalContext> context,
    const SwapchainDesc& desc
)
    : m_context(std::move(context)),
      m_layer(PrepareLayer(*m_context, desc)),
      m_pipeline(
          *m_context,
          {metal::PlaceFrame.code, metal::ShadeFrame.code, layer_format, BlendMode::Opaque},
          std::nullopt
      ),
      m_width(desc.width),
      m_height(desc.height)
{
}

uint32_t MetalSwapchain::GetWidth() const
{
    return m_width;
}

uint32_t MetalSwapchain::GetHeight() const
{
    return m_height;
}

display::ColorSpace MetalSwapchain::GetColorSpace() const
{
    return display::ColorSpace::Srgb;
}

std::vector<display::ColorSpace> MetalSwapchain::ListColorSpaces() const
{
    return {display::ColorSpace::Srgb};
}

void MetalSwapchain::SetColorSpace(display::ColorSpace color_space)
{
    RequireOffered(ListColorSpaces(), color_space);
}

void MetalSwapchain::Resize(uint32_t width, uint32_t height)
{
    m_width = width;
    m_height = height;
}

void MetalSwapchain::Acquire(IQueue& queue)
{
    const bool has_area = m_width > 0 && m_height > 0;
    if (!has_area)
        return;

    const MetalPool pool;
    if (m_queue != &queue)
    {
        static_cast<MetalQueue&>(queue).GetHandle().addResidencySet(m_layer->residencySet());
        m_queue = &queue;
    }

    m_layer->setDrawableSize(MakeSize(m_width, m_height));
    m_acquired = NS::RetainPtr(m_layer->nextDrawable());
}

void MetalSwapchain::Record(ICommandList& commands, const PresentSource& source)
{
    if (!m_acquired)
        return;

    try
    {
        commands.RequireGraphicsQueue("Presenting");
        RecordFrame(static_cast<MetalCommandList&>(commands), source);
    }
    catch (...)
    {
        m_acquired.reset();
        throw;
    }
    static_cast<MetalQueue*>(m_queue)->GetHandle().wait(m_acquired.get());
}

void MetalSwapchain::Present(IQueue& queue, const IFence&, uint64_t)
{
    if (!m_acquired)
        return;

    static_cast<MetalQueue&>(queue).GetHandle().signalDrawable(m_acquired.get());
    m_acquired->present();
    m_acquired.reset();
}

void MetalSwapchain::RecordFrame(MetalCommandList& commands, const PresentSource& source)
{
    if (const auto* shown = std::get_if<PresentTexture>(&source))
        Show(commands, RequireShownTexture(shown->texture));
    else
        Show(commands, *StagePixels(commands, std::get<PresentPixels>(source)));
}

std::shared_ptr<const MetalTexture> MetalSwapchain::StagePixels(
    MetalCommandList& commands,
    const PresentPixels& pixels
)
{
    const TextureDesc desc = DescribeStaging(pixels);
    if (!m_staging || !HoldsPixels(*m_staging, pixels))
        m_staging = std::make_shared<const MetalTexture>(m_context, desc);

    commands.Keep(m_staging);
    const MTL::Buffer& buffer = static_cast<const MetalBuffer&>(pixels.buffer).GetHandle();
    commands.Add(
        MetalTextureWrite{*m_staging, {{buffer, pixels.offset, DescribeLevelRegion(desc, 0)}}}
    );
    return m_staging;
}

void MetalSwapchain::Show(MetalCommandList& commands, const ITexture& image) const
{
    const TextureFilterMode filter =
        image.CanFilterLinearly() ? TextureFilterMode::Linear : TextureFilterMode::Closest;
    const SamplerDesc sampler = {
        filter,
        TextureFilterMode::Closest,
        {TextureAddressMode::Clamp, TextureAddressMode::Clamp, TextureAddressMode::Clamp},
        BorderTexels::Float
    };
    const auto sampled = std::make_shared<const MetalSampledTexture>(m_context, image, sampler);
    commands.Keep(sampled);

    constexpr uint32_t corner_count = 3;
    const metal::ShadeFrameParameters parameters = {sampled->GetHandle()};
    MetalDraw draw = commands.PrepareDraw(m_pipeline, &parameters);
    draw.vertex_count = corner_count;
    commands.Add(MetalRenderPass{*m_acquired->texture(), std::nullopt, {draw}});
}

}  // namespace chrono_compute

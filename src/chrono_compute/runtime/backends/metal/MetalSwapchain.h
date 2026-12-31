// SPDX-License-Identifier: BSD-3-Clause

#pragma once

#include <cstdint>
#include <memory>
#include <vector>

#include <QuartzCore/QuartzCore.hpp>

#include "chrono_compute/runtime/backends/ISwapchain.h"
#include "chrono_compute/runtime/backends/metal/MetalCommandList.h"
#include "chrono_compute/runtime/backends/metal/MetalContext.h"
#include "chrono_compute/runtime/backends/metal/MetalGraphicsPipeline.h"
#include "chrono_compute/runtime/backends/metal/MetalTexture.h"

namespace chrono_compute {

class MetalSwapchain : public ISwapchain {
  public:
    MetalSwapchain(std::shared_ptr<const MetalContext> context, const SwapchainDesc& desc);

    uint32_t GetWidth() const override;
    uint32_t GetHeight() const override;

    display::ColorSpace GetColorSpace() const override;
    std::vector<display::ColorSpace> ListColorSpaces() const override;

    void Resize(uint32_t width, uint32_t height) override;
    void SetColorSpace(display::ColorSpace color_space) override;
    void Acquire(IQueue& queue) override;
    void Record(ICommandList& commands, const PresentSource& source) override;
    void Present(IQueue& queue, const IFence& fence, uint64_t value) override;

  private:
    void RecordFrame(MetalCommandList& commands, const PresentSource& source);
    std::shared_ptr<const MetalTexture> StagePixels(
        MetalCommandList& commands,
        const PresentPixels& pixels
    );
    void Show(MetalCommandList& commands, const ITexture& image) const;

    std::shared_ptr<const MetalContext> m_context;
    NS::SharedPtr<CA::MetalLayer> m_layer;
    MetalRenderPipeline m_pipeline;
    uint32_t m_width;
    uint32_t m_height;
    IQueue* m_queue = nullptr;
    NS::SharedPtr<CA::MetalDrawable> m_acquired;
    std::shared_ptr<const MetalTexture> m_staging;
};

}  // namespace chrono_compute

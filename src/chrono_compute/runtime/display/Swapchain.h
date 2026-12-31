// SPDX-License-Identifier: BSD-3-Clause

#pragma once

#include <cstdint>
#include <memory>
#include <vector>

#include "chrono_compute/runtime/array/AnyArray.h"
#include "chrono_compute/runtime/backends/ISwapchain.h"
#include "chrono_compute/runtime/device/Device.h"
#include "chrono_compute/runtime/device/Stream.h"
#include "chrono_compute/runtime/texture/Texture.h"

namespace chrono_compute::display {

struct SwapchainOptions {
    uint32_t width;
    uint32_t height;
    PresentMode present_mode = PresentMode::Fifo;
};

class Swapchain {
  public:
    Swapchain(const Device& device, const NativeSurface& surface, const SwapchainOptions& options);
    Swapchain(const Stream& stream, const NativeSurface& surface, const SwapchainOptions& options);

    const Device& GetDevice() const;
    uint32_t GetWidth() const;
    uint32_t GetHeight() const;
    ColorSpace GetColorSpace() const;
    std::vector<ColorSpace> ListColorSpaces() const;

    void Resize(uint32_t width, uint32_t height) const;
    void SetColorSpace(ColorSpace color_space) const;
    void Present(const AnyArray& pixels, const Stream& stream) const;
    void Present(const Texture& texture, const Stream& stream) const;

  private:
    void Show(const PresentSource& source, const Stream& stream) const;

    Stream m_stream;
    std::shared_ptr<ISwapchain> m_swapchain;
};

}  // namespace chrono_compute::display

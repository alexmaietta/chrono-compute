// SPDX-License-Identifier: BSD-3-Clause

#pragma once

#include <cstddef>
#include <cstdint>
#include <variant>
#include <vector>

#include "chrono_compute/runtime/backends/IBuffer.h"
#include "chrono_compute/runtime/backends/ICommandList.h"
#include "chrono_compute/runtime/backends/IFence.h"
#include "chrono_compute/runtime/backends/IQueue.h"
#include "chrono_compute/runtime/backends/ITexture.h"

namespace chrono_compute::display {

struct WaylandSurface {
    void* display;
    void* surface;
};

struct XlibSurface {
    void* display;
    unsigned long window;
};

struct XcbSurface {
    void* connection;
    uint32_t window;
};

struct Win32Surface {
    void* instance;
    void* window;
};

struct MetalLayerSurface {
    void* layer;
};

struct HeadlessSurface {};

using NativeSurface = std::variant<
    WaylandSurface,
    XlibSurface,
    XcbSurface,
    Win32Surface,
    MetalLayerSurface,
    HeadlessSurface>;

enum class PresentMode { Fifo, Mailbox, Immediate };

enum class ColorSpace { Srgb, Hdr10, ScRgb };

}  // namespace chrono_compute::display

namespace chrono_compute {

struct PresentPixels {
    const IBuffer& buffer;
    size_t offset;
    uint32_t width;
    uint32_t height;
    TextureFormat format;
};

struct PresentTexture {
    const ITexture& texture;
};

using PresentSource = std::variant<PresentPixels, PresentTexture>;

void RequireColorTexels(TextureFormat format);
const ITexture& RequireShownTexture(const ITexture& texture);
TextureDesc DescribeStaging(const PresentPixels& pixels);
bool HoldsPixels(const ITexture& staging, const PresentPixels& pixels);
void RequireOffered(
    const std::vector<display::ColorSpace>& offered,
    display::ColorSpace color_space
);

struct SwapchainDesc {
    display::NativeSurface surface;
    uint32_t width;
    uint32_t height;
    display::PresentMode present_mode;
};

class ISwapchain {
  public:
    virtual ~ISwapchain() = default;

    virtual uint32_t GetWidth() const = 0;
    virtual uint32_t GetHeight() const = 0;

    virtual display::ColorSpace GetColorSpace() const = 0;
    virtual std::vector<display::ColorSpace> ListColorSpaces() const = 0;

    virtual void Resize(uint32_t width, uint32_t height) = 0;
    virtual void SetColorSpace(display::ColorSpace color_space) = 0;
    virtual void Acquire(IQueue& queue) = 0;
    virtual void Record(ICommandList& commands, const PresentSource& source) = 0;
    virtual void Present(IQueue& queue, const IFence& fence, uint64_t value) = 0;
};

}  // namespace chrono_compute

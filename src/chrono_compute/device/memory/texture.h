// SPDX-License-Identifier: BSD-3-Clause
#pragma once

#include <cstddef>
#include <cstdint>
#include <optional>
#include <string>
#include <string_view>

#include "chrono_compute/device/interop.h"
#include "chrono_compute/device/kernels/textures.h"
#include "chrono_compute/device/ref.h"
#include "chrono_compute/device_export.h"

namespace chrono_compute::device {

class Device;

enum class Format : uint32_t {
    R8Unorm,
    R8Snorm,
    R8Uint,
    R8Sint,
    Rg8Unorm,
    Rg8Snorm,
    Rg8Uint,
    Rg8Sint,
    Rgba8Unorm,
    Rgba8Snorm,
    Rgba8Uint,
    Rgba8Sint,
    Rgba8Srgb,
    R16Unorm,
    R16Snorm,
    R16Uint,
    R16Sint,
    R16Float,
    Rg16Unorm,
    Rg16Snorm,
    Rg16Uint,
    Rg16Sint,
    Rg16Float,
    Rgba16Unorm,
    Rgba16Snorm,
    Rgba16Uint,
    Rgba16Sint,
    Rgba16Float,
    Bgra8Unorm,
    Bgra8Srgb,
    R32Uint,
    R32Sint,
    R32Float,
    Rg32Uint,
    Rg32Sint,
    Rg32Float,
    Rgba32Uint,
    Rgba32Sint,
    Rgba32Float,
    Rgb10A2Unorm,
    Rgb10A2Uint,
    Rg11B10Float,
    Rgb9E5Float,
    D16Unorm,
    D32Float,
    D24UnormS8Uint,
    D32FloatS8Uint,
    Bc1Unorm,
    Bc1Srgb,
    Bc2Unorm,
    Bc2Srgb,
    Bc3Unorm,
    Bc3Srgb,
    Bc4Unorm,
    Bc4Snorm,
    Bc5Unorm,
    Bc5Snorm,
    Bc6hUfloat,
    Bc6hSfloat,
    Bc7Unorm,
    Bc7Srgb,
    Etc2Rgb8Unorm,
    Etc2Rgb8Srgb,
    Etc2Rgb8A1Unorm,
    Etc2Rgb8A1Srgb,
    Etc2Rgba8Unorm,
    Etc2Rgba8Srgb,
    EacR11Unorm,
    EacR11Snorm,
    EacRg11Unorm,
    EacRg11Snorm,
    Astc4x4Unorm,
    Astc4x4Srgb,
    Astc5x4Unorm,
    Astc5x4Srgb,
    Astc5x5Unorm,
    Astc5x5Srgb,
    Astc6x5Unorm,
    Astc6x5Srgb,
    Astc6x6Unorm,
    Astc6x6Srgb,
    Astc8x5Unorm,
    Astc8x5Srgb,
    Astc8x6Unorm,
    Astc8x6Srgb,
    Astc8x8Unorm,
    Astc8x8Srgb,
    Astc10x5Unorm,
    Astc10x5Srgb,
    Astc10x6Unorm,
    Astc10x6Srgb,
    Astc10x8Unorm,
    Astc10x8Srgb,
    Astc10x10Unorm,
    Astc10x10Srgb,
    Astc12x10Unorm,
    Astc12x10Srgb,
    Astc12x12Unorm,
    Astc12x12Srgb,
};

inline constexpr size_t kFormatCount = size_t(Format::Astc12x12Srgb) + 1;

enum class FormatEncoding : uint32_t { Unorm, Snorm, Uint, Sint, Float, Depth, DepthStencil };

struct FormatInfo {
    uint32_t blockWidth = 1;
    uint32_t blockHeight = 1;
    uint32_t blockDepth = 1;
    uint32_t bytesPerBlock = 0;
    uint32_t channels = 0;
    FormatEncoding encoding = FormatEncoding::Unorm;
    bool srgb = false;
    bool compressed = false;
};

CHRONO_COMPUTE_DEVICE_API FormatInfo DescribeFormat(Format format);

CHRONO_COMPUTE_DEVICE_API std::string_view FormatName(Format format);

enum class TextureType : uint32_t {
    Texture1D,
    Texture1DArray,
    Texture2D,
    Texture2DArray,
    Texture3D,
    Cube,
    CubeArray,
};

enum class TextureUsage : uint32_t {
    None = 0,
    Sampled = 1u << 0,
    Storage = 1u << 1,
    RenderTarget = 1u << 2,
    DepthStencil = 1u << 3,
    CopySource = 1u << 4,
    CopyDestination = 1u << 5,
    Exportable = 1u << 6,
};

constexpr TextureUsage operator|(TextureUsage left, TextureUsage right) {
    return TextureUsage(uint32_t(left) | uint32_t(right));
}

constexpr TextureUsage& operator|=(TextureUsage& left, TextureUsage right) {
    return left = left | right;
}

constexpr bool Includes(TextureUsage usages, TextureUsage usage) {
    return (uint32_t(usages) & uint32_t(usage)) == uint32_t(usage);
}

inline constexpr uint32_t kAllLevels = ~0u;
inline constexpr uint32_t kAllLayers = ~0u;

enum class TextureAspect : uint32_t { All, Depth, Stencil };

struct TextureExtent {
    uint32_t width = 1;
    uint32_t height = 1;
    uint32_t depth = 1;
};

struct TextureOffset {
    uint32_t x = 0;
    uint32_t y = 0;
    uint32_t z = 0;
};

struct TextureDesc {
    Format format = Format::Rgba8Unorm;
    TextureType type = TextureType::Texture2D;
    TextureExtent size;
    TextureUsage usage = TextureUsage::None;
    uint32_t levels = 1;
    uint32_t layers = 1;
    uint32_t samples = 1;
    std::string label;
};

struct TextureRegion {
    uint32_t level = 0;
    uint32_t firstLayer = 0;
    uint32_t layers = 1;
    TextureOffset offset;
    std::optional<TextureExtent> size;
};

struct TextureView {
    uint32_t firstLevel = 0;
    uint32_t levels = kAllLevels;
    uint32_t firstLayer = 0;
    uint32_t layers = kAllLayers;
    std::optional<Format> format;
    TextureAspect aspect = TextureAspect::All;
};

enum class Filter : uint32_t { Nearest, Linear };

enum class AddressMode : uint32_t { Repeat, MirroredRepeat, ClampToEdge, ClampToBorder };

enum class CompareOp : uint32_t {
    Never,
    Less,
    Equal,
    LessOrEqual,
    Greater,
    NotEqual,
    GreaterOrEqual,
    Always,
};

enum class Reduction : uint32_t { Average, Minimum, Maximum };

enum class BorderColor : uint32_t { TransparentBlack, OpaqueBlack, OpaqueWhite };

inline constexpr float kNoLodClamp = 1000.0f;

struct SamplerDesc {
    Filter minFilter = Filter::Linear;
    Filter magFilter = Filter::Linear;
    Filter mipFilter = Filter::Linear;
    AddressMode addressU = AddressMode::Repeat;
    AddressMode addressV = AddressMode::Repeat;
    AddressMode addressW = AddressMode::Repeat;
    float maxAnisotropy = 1.0f;
    float minLod = 0.0f;
    float maxLod = kNoLodClamp;
    float lodBias = 0.0f;
    std::optional<CompareOp> compare;
    Reduction reduction = Reduction::Average;
    BorderColor border = BorderColor::TransparentBlack;
};

class CHRONO_COMPUTE_DEVICE_API Sampler : public RefCounted {
  public:
    ~Sampler() override;

    Device& GetDevice() const;
    const SamplerDesc& Desc() const;

  private:
    Sampler(Ref<Device> device, SamplerDesc desc);

    Ref<Device> m_device;
    SamplerDesc m_desc;
};

class CHRONO_COMPUTE_DEVICE_API Texture : public RefCounted {
  public:
    ~Texture() override;

    Device& GetDevice() const;
    const TextureDesc& Desc() const;

    SampledHandle Sampled(const Sampler& sampler, const TextureView& view = {}) const;
    StorageHandle Storage(uint32_t level = 0, const TextureView& view = {}) const;
    ExportedMemory Export() const;

  private:
    Texture(Ref<Device> device, TextureDesc desc);

    Ref<Device> m_device;
    TextureDesc m_desc;
};

} // namespace chrono_compute::device

// SPDX-License-Identifier: BSD-3-Clause

#pragma once

#include <array>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <optional>
#include <variant>

#include "chrono_compute/runtime/array/AnyArray.h"
#include "chrono_compute/runtime/array/Array.h"
#include "chrono_compute/runtime/backends/ISampledTexture.h"
#include "chrono_compute/runtime/backends/IStorageTexture.h"
#include "chrono_compute/runtime/backends/ITexture.h"
#include "chrono_compute/runtime/device/Device.h"
#include "chrono_compute/runtime/device/Stream.h"
#include "chrono_compute/runtime/types/DataType.h"
#include "chrono_compute/runtime/types/TextureView.h"

namespace chrono_compute {

struct TextureAllocation {
    uint32_t num_mip_levels = 1;
    bool surface_access = false;
    std::optional<TextureFormat> format = std::nullopt;
    bool requires_grad = false;
};

struct TextureLayout {
    uint32_t width = 1;
    uint32_t height = 1;
    uint32_t depth = 1;
    int32_t num_channels = 1;
    ScalarType dtype = ScalarType::Float32;
    TextureAllocation allocation = {};
};

enum class TextureMode { Hardware, Software };

struct TextureSampling {
    std::optional<TextureFilterMode> filter_mode;
    std::array<TextureAddressMode, 3> address_modes =
        {TextureAddressMode::Clamp, TextureAddressMode::Clamp, TextureAddressMode::Clamp};
    bool normalized_coords = true;
    std::optional<TextureFilterMode> mip_filter_mode;
    std::optional<TextureMode> mode;
};

struct TextureBinding {
    uint64_t handle;
    uint64_t surfaces;
    uint64_t grads;
    uint32_t format;
    uint32_t sampling;
};

struct HardwareTexels {
    std::shared_ptr<ITexture> texture;
    std::optional<std::shared_ptr<ISampledTexture>> sampled_texture;
    std::optional<std::shared_ptr<IStorageTexture>> storage_texture;
};

struct SoftwareTexels {
    Array<uint32_t> words;
    std::optional<Array<uint32_t>> decoded_blocks;
};

class Texture {
  public:
    Texture(
        const Device& device,
        std::unique_ptr<ITexture> texture,
        const TextureSampling& sampling = {}
    );

    Texture(const Device& device, const TextureDesc& desc, const TextureSampling& sampling = {});

    const Device& GetDevice() const;
    TextureDimension GetDimension() const;
    int32_t GetNdim() const;
    uint32_t GetWidth() const;
    uint32_t GetHeight() const;
    uint32_t GetDepth() const;
    uint32_t GetLayerCount() const;
    int32_t GetNumChannels() const;
    DataType GetDtype() const;
    uint32_t GetNumMipLevels() const;
    bool IsMipmapped() const;
    TextureFormat GetFormat() const;
    TextureUsage GetUsage() const;
    size_t GetSize() const;
    TextureFilterMode GetFilterMode() const;
    TextureFilterMode GetMipFilterMode() const;
    TextureAddressMode GetAddressModeU() const;
    TextureAddressMode GetAddressModeV() const;
    TextureAddressMode GetAddressModeW() const;
    bool GetNormalizedCoords() const;
    TextureMode GetMode() const;
    const TextureDesc& GetDesc() const;
    ITexture& GetBackend() const;
    uint64_t GetSampledHandle() const;

    bool SharesTexels(const Texture& other) const;
    Texture WithSampling(const TextureSampling& sampling) const;

    bool RequiresGrad() const;
    std::optional<AnyArray> GetGrad(uint32_t level = 0) const;
    std::optional<AnyArray> GetGradTexels() const;

    void CopyFrom(
        const AnyArray& source,
        const Stream& stream,
        uint32_t level = 0,
        const std::array<uint32_t, 3>& offset = {}
    ) const;
    void CopyFrom(const Texture& source, const Stream& stream) const;
    void CopyTo(
        const AnyArray& target,
        const Stream& stream,
        uint32_t level = 0,
        const std::array<uint32_t, 3>& offset = {}
    ) const;
    void CopyTo(const Texture& target, const Stream& stream) const;
    void GenerateMips(const Stream& stream) const;

  protected:
    Texture(
        const Stream& stream,
        TextureDimension dimension,
        const TextureLayout& layout,
        const TextureSampling& sampling
    );
    Texture(
        const AnyArray& data,
        TextureDimension dimension,
        const Stream& stream,
        const TextureAllocation& allocation,
        const TextureSampling& sampling
    );

    TextureBinding DescribeBinding() const;
    void ChangeSampling(const TextureSampling& sampling);

  private:
    Texture(
        const Device& device,
        TextureDimension dimension,
        const TextureLayout& layout,
        const TextureSampling& sampling
    );

    void Clear(const Stream& stream);
    void Upload(const AnyArray& source, const TextureRegion& region, const Stream& stream) const;
    void Download(const AnyArray& target, const TextureRegion& region, const Stream& stream) const;
    TextureRegion LocateRegion(
        const AnyArray& texels,
        uint32_t level,
        const std::array<uint32_t, 3>& offset
    ) const;
    void RequireUsage(TextureUsage usage, const char* action) const;
    void CopyLevelFrom(const Texture& source, uint32_t level, const Stream& stream) const;
    bool CanDownsampleInPlace() const;
    void DownsampleInPlace(const Stream& stream) const;
    void DownsampleThroughScratch(const AnyArray& base, const Stream& stream) const;
    std::optional<AnyArray> ViewGrad(const TextureRegion& region, const DataType& dtype) const;
    void RecordMips(const Stream& stream) const;

    Device m_device;
    TextureDesc m_desc;
    SamplerDesc m_sampler;
    bool m_normalized_coords;
    std::variant<HardwareTexels, SoftwareTexels> m_texels;
    std::optional<SoftwareTexels> m_grads;
};

class Texture1D : public Texture {
  public:
    Texture1D(
        const Stream& stream,
        const TextureLayout& layout,
        const TextureSampling& sampling = {}
    );
    Texture1D(
        const AnyArray& data,
        const Stream& stream,
        const TextureAllocation& allocation = {},
        const TextureSampling& sampling = {}
    );

    Texture1D WithSampling(const TextureSampling& sampling) const;
    operator Texture1DView() const;
};

class Texture2D : public Texture {
  public:
    Texture2D(
        const Stream& stream,
        const TextureLayout& layout,
        const TextureSampling& sampling = {}
    );
    Texture2D(
        const AnyArray& data,
        const Stream& stream,
        const TextureAllocation& allocation = {},
        const TextureSampling& sampling = {}
    );

    Texture2D WithSampling(const TextureSampling& sampling) const;
    operator Texture2DView() const;
};

class Texture3D : public Texture {
  public:
    Texture3D(
        const Stream& stream,
        const TextureLayout& layout,
        const TextureSampling& sampling = {}
    );
    Texture3D(
        const AnyArray& data,
        const Stream& stream,
        const TextureAllocation& allocation = {},
        const TextureSampling& sampling = {}
    );

    Texture3D WithSampling(const TextureSampling& sampling) const;
    operator Texture3DView() const;
};

class TextureCube : public Texture {
  public:
    TextureCube(
        const Stream& stream,
        const TextureLayout& layout,
        const TextureSampling& sampling = {}
    );
    TextureCube(
        const AnyArray& data,
        const Stream& stream,
        const TextureAllocation& allocation = {},
        const TextureSampling& sampling = {}
    );

    TextureCube WithSampling(const TextureSampling& sampling) const;
    operator TextureCubeView() const;
};

}  // namespace chrono_compute

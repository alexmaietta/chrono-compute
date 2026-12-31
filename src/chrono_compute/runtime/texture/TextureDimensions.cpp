// SPDX-License-Identifier: BSD-3-Clause

#include "chrono_compute/runtime/texture/Texture.h"

namespace chrono_compute {

Texture1D::Texture1D(
    const Stream& stream,
    const TextureLayout& layout,
    const TextureSampling& sampling
)
    : Texture(stream, TextureDimension::Texture1D, layout, sampling)
{
}

Texture1D::Texture1D(
    const AnyArray& data,
    const Stream& stream,
    const TextureAllocation& allocation,
    const TextureSampling& sampling
)
    : Texture(data, TextureDimension::Texture1D, stream, allocation, sampling)
{
}

Texture1D Texture1D::WithSampling(const TextureSampling& sampling) const
{
    Texture1D sampled = *this;
    sampled.ChangeSampling(sampling);
    return sampled;
}

Texture1D::operator Texture1DView() const
{
    const TextureBinding binding = DescribeBinding();
    return {
        binding.handle,
        binding.surfaces,
        binding.grads,
        binding.format,
        binding.sampling,
        GetWidth()
    };
}

Texture2D::Texture2D(
    const Stream& stream,
    const TextureLayout& layout,
    const TextureSampling& sampling
)
    : Texture(stream, TextureDimension::Texture2D, layout, sampling)
{
}

Texture2D::Texture2D(
    const AnyArray& data,
    const Stream& stream,
    const TextureAllocation& allocation,
    const TextureSampling& sampling
)
    : Texture(data, TextureDimension::Texture2D, stream, allocation, sampling)
{
}

Texture2D Texture2D::WithSampling(const TextureSampling& sampling) const
{
    Texture2D sampled = *this;
    sampled.ChangeSampling(sampling);
    return sampled;
}

Texture2D::operator Texture2DView() const
{
    const TextureBinding binding = DescribeBinding();
    return {
        binding.handle,
        binding.surfaces,
        binding.grads,
        binding.format,
        binding.sampling,
        GetWidth(),
        GetHeight()
    };
}

Texture3D::Texture3D(
    const Stream& stream,
    const TextureLayout& layout,
    const TextureSampling& sampling
)
    : Texture(stream, TextureDimension::Texture3D, layout, sampling)
{
}

Texture3D::Texture3D(
    const AnyArray& data,
    const Stream& stream,
    const TextureAllocation& allocation,
    const TextureSampling& sampling
)
    : Texture(data, TextureDimension::Texture3D, stream, allocation, sampling)
{
}

Texture3D Texture3D::WithSampling(const TextureSampling& sampling) const
{
    Texture3D sampled = *this;
    sampled.ChangeSampling(sampling);
    return sampled;
}

Texture3D::operator Texture3DView() const
{
    const TextureBinding binding = DescribeBinding();
    return {
        binding.handle,
        binding.surfaces,
        binding.grads,
        binding.format,
        binding.sampling,
        GetWidth(),
        GetHeight(),
        GetDepth()
    };
}

TextureCube::TextureCube(
    const Stream& stream,
    const TextureLayout& layout,
    const TextureSampling& sampling
)
    : Texture(stream, TextureDimension::TextureCube, layout, sampling)
{
}

TextureCube::TextureCube(
    const AnyArray& data,
    const Stream& stream,
    const TextureAllocation& allocation,
    const TextureSampling& sampling
)
    : Texture(data, TextureDimension::TextureCube, stream, allocation, sampling)
{
}

TextureCube TextureCube::WithSampling(const TextureSampling& sampling) const
{
    TextureCube sampled = *this;
    sampled.ChangeSampling(sampling);
    return sampled;
}

TextureCube::operator TextureCubeView() const
{
    const TextureBinding binding = DescribeBinding();
    return {
        binding.handle,
        binding.surfaces,
        binding.grads,
        binding.format,
        binding.sampling,
        GetWidth()
    };
}

}  // namespace chrono_compute

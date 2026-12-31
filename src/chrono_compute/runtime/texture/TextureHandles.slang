// SPDX-License-Identifier: BSD-3-Clause

#pragma once

namespace chrono_compute {

[ForceInline]
T FindResource<T : IOpaqueDescriptor>(uint64_t handle)
{
    __target_switch
    {
    case metal:
        return *(*(DescriptorHandle<T>*)handle);
    default:
        return *reinterpret<DescriptorHandle<T>>(handle);
    }
}

[ForceInline]
SamplerState FindMetalSampler(uint64_t handle)
{
    return FindResource<SamplerState>(handle + uint64_t(sizeof(uint64_t)));
}

static const float line_center = 0.5f;

T LoadLine<T : ITexelElement>(uint64_t handle, int texel, int level)
{
    __target_switch
    {
    case metal:
        return FindResource<Texture2D<T>>(handle).Load(int3(texel, 0, level));
    default:
        return FindResource<Sampler1D<T>>(handle).Load(int2(texel, level));
    }
}

T SampleLine<T : ITexelElement>(uint64_t handle, float position, float lod)
{
    __target_switch
    {
    case metal:
        return FindResource<Texture2D<T>>(handle).SampleLevel(FindMetalSampler(handle), float2(position, line_center), lod);
    default:
        return FindResource<Sampler1D<T>>(handle).SampleLevel(position, lod);
    }
}

T SampleLineFootprint<T : ITexelElement>(uint64_t handle, float position, float across, float down)
{
    __target_switch
    {
    case metal:
        return FindResource<Texture2D<T>>(handle)
            .SampleGrad(FindMetalSampler(handle), float2(position, line_center), float2(across, 0.0f), float2(down, 0.0f));
    default:
        return FindResource<Sampler1D<T>>(handle).SampleGrad(position, across, down);
    }
}

T LoadImage<T : ITexelElement>(uint64_t handle, int2 texel, int level)
{
    __target_switch
    {
    case metal:
        return FindResource<Texture2D<T>>(handle).Load(int3(texel, level));
    default:
        return FindResource<Sampler2D<T>>(handle).Load(int3(texel, level));
    }
}

T SampleImage<T : ITexelElement>(uint64_t handle, float2 position, float lod)
{
    __target_switch
    {
    case metal:
        return FindResource<Texture2D<T>>(handle).SampleLevel(FindMetalSampler(handle), position, lod);
    default:
        return FindResource<Sampler2D<T>>(handle).SampleLevel(position, lod);
    }
}

T SampleImageFootprint<T : ITexelElement>(uint64_t handle, float2 position, float2 across, float2 down)
{
    __target_switch
    {
    case metal:
        return FindResource<Texture2D<T>>(handle)
            .SampleGrad(FindMetalSampler(handle), position, across, down);
    default:
        return FindResource<Sampler2D<T>>(handle).SampleGrad(position, across, down);
    }
}

T LoadVolume<T : ITexelElement>(uint64_t handle, int3 texel, int level)
{
    __target_switch
    {
    case metal:
        return FindResource<Texture3D<T>>(handle).Load(int4(texel, level));
    default:
        return FindResource<Sampler3D<T>>(handle).Load(int4(texel, level));
    }
}

T SampleVolume<T : ITexelElement>(uint64_t handle, float3 position, float lod)
{
    __target_switch
    {
    case metal:
        return FindResource<Texture3D<T>>(handle).SampleLevel(FindMetalSampler(handle), position, lod);
    default:
        return FindResource<Sampler3D<T>>(handle).SampleLevel(position, lod);
    }
}

T SampleVolumeFootprint<T : ITexelElement>(uint64_t handle, float3 position, float3 across, float3 down)
{
    __target_switch
    {
    case metal:
        return FindResource<Texture3D<T>>(handle)
            .SampleGrad(FindMetalSampler(handle), position, across, down);
    default:
        return FindResource<Sampler3D<T>>(handle).SampleGrad(position, across, down);
    }
}

T SampleCube<T : ITexelElement>(uint64_t handle, float3 direction, float lod)
{
    __target_switch
    {
    case metal:
        return FindResource<TextureCube<T>>(handle).SampleLevel(FindMetalSampler(handle), direction, lod);
    default:
        return FindResource<SamplerCube<T>>(handle).SampleLevel(direction, lod);
    }
}

T SampleCubeFootprint<T : ITexelElement>(uint64_t handle, float3 direction, float3 across, float3 down)
{
    __target_switch
    {
    case metal:
        return FindResource<TextureCube<T>>(handle)
            .SampleGrad(FindMetalSampler(handle), direction, across, down);
    default:
        return FindResource<SamplerCube<T>>(handle).SampleGrad(direction, across, down);
    }
}

}  // namespace chrono_compute

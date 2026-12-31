// SPDX-License-Identifier: BSD-3-Clause

#pragma once

#include "chrono_compute/runtime/texture/TextureHandles.slang"
#include "chrono_compute/runtime/types/Prelude.h"

namespace chrono_compute {

uint64_t FindSurface(uint64_t surfaces, int level)
{
    __target_switch
    {
    case cuda:
        return ((uint64_t*)surfaces)[level];
    case metal:
        return surfaces + uint64_t(level) * uint64_t(sizeof(uint64_t));
    default:
        return surfaces + uint64_t(level);
    }
}

uint4 JoinHalves(uint4 halves)
{
    return uint4(halves.x | halves.y << 16, halves.z | halves.w << 16, 0, 0);
}

uint4 SplitHalves(uint2 words)
{
    static const uint low_half = 0xFFFF;
    return uint4(words.x & low_half, words.x >> 16, words.y & low_half, words.y >> 16);
}

uint4 ReadLine(uint64_t surface, int texel, uint32_t size)
{
    __target_switch
    {
    case cuda:
        if (size == 1)
            return uint4(uint(FindResource<RWTexture1D<uint8_t>>(surface)[texel]), 0, 0, 0);
        if (size == 2)
            return uint4(uint(FindResource<RWTexture1D<uint16_t>>(surface)[texel]), 0, 0, 0);
        if (size == 4)
            return uint4(FindResource<RWTexture1D<uint>>(surface)[texel], 0, 0, 0);
        if (size == 8)
            return uint4(FindResource<RWTexture1D<uint2>>(surface)[texel], 0, 0);
        return FindResource<RWTexture1D<uint4>>(surface)[texel];
    case metal:
        return ReadImage(surface, int2(texel, 0), size);
    default:
        if (size <= 4)
            return uint4(FindResource<RWTexture1D<uint>>(surface)[texel], 0, 0, 0);
        if (size == 8)
            return uint4(FindResource<RWTexture1D<uint2>>(surface)[texel], 0, 0);
        return FindResource<RWTexture1D<uint4>>(surface)[texel];
    }
}

uint4 ReadImage(uint64_t surface, int2 texel, uint32_t size)
{
    __target_switch
    {
    case cuda:
        if (size == 1)
            return uint4(uint(FindResource<RWTexture2D<uint8_t>>(surface)[texel]), 0, 0, 0);
        if (size == 2)
            return uint4(uint(FindResource<RWTexture2D<uint16_t>>(surface)[texel]), 0, 0, 0);
        if (size == 4)
            return uint4(FindResource<RWTexture2D<uint>>(surface)[texel], 0, 0, 0);
        if (size == 8)
            return uint4(FindResource<RWTexture2D<uint2>>(surface)[texel], 0, 0);
        return FindResource<RWTexture2D<uint4>>(surface)[texel];
    case metal:
        if (size <= 4)
            return uint4(FindResource<RWTexture2D<uint>>(surface)[texel], 0, 0, 0);
        if (size == 8)
            return JoinHalves(FindResource<RWTexture2D<uint4>>(surface)[texel]);
        return FindResource<RWTexture2D<uint4>>(surface)[texel];
    default:
        if (size <= 4)
            return uint4(FindResource<RWTexture2D<uint>>(surface)[texel], 0, 0, 0);
        if (size == 8)
            return uint4(FindResource<RWTexture2D<uint2>>(surface)[texel], 0, 0);
        return FindResource<RWTexture2D<uint4>>(surface)[texel];
    }
}

uint4 ReadVolume(uint64_t surface, int3 texel, uint32_t size)
{
    __target_switch
    {
    case cuda:
        if (size == 1)
            return uint4(uint(FindResource<RWTexture3D<uint8_t>>(surface)[texel]), 0, 0, 0);
        if (size == 2)
            return uint4(uint(FindResource<RWTexture3D<uint16_t>>(surface)[texel]), 0, 0, 0);
        if (size == 4)
            return uint4(FindResource<RWTexture3D<uint>>(surface)[texel], 0, 0, 0);
        if (size == 8)
            return uint4(FindResource<RWTexture3D<uint2>>(surface)[texel], 0, 0);
        return FindResource<RWTexture3D<uint4>>(surface)[texel];
    case metal:
        if (size <= 4)
            return uint4(FindResource<RWTexture3D<uint>>(surface)[texel], 0, 0, 0);
        if (size == 8)
            return JoinHalves(FindResource<RWTexture3D<uint4>>(surface)[texel]);
        return FindResource<RWTexture3D<uint4>>(surface)[texel];
    default:
        if (size <= 4)
            return uint4(FindResource<RWTexture3D<uint>>(surface)[texel], 0, 0, 0);
        if (size == 8)
            return uint4(FindResource<RWTexture3D<uint2>>(surface)[texel], 0, 0);
        return FindResource<RWTexture3D<uint4>>(surface)[texel];
    }
}

uint4 ReadFaces(uint64_t surface, int3 texel, uint32_t size)
{
    __target_switch
    {
    case cuda:
        if (size == 1)
            return uint4(uint(FindResource<RWTexture2DArray<uint8_t>>(surface)[texel]), 0, 0, 0);
        if (size == 2)
            return uint4(uint(FindResource<RWTexture2DArray<uint16_t>>(surface)[texel]), 0, 0, 0);
        if (size == 4)
            return uint4(FindResource<RWTexture2DArray<uint>>(surface)[texel], 0, 0, 0);
        if (size == 8)
            return uint4(FindResource<RWTexture2DArray<uint2>>(surface)[texel], 0, 0);
        return FindResource<RWTexture2DArray<uint4>>(surface)[texel];
    case metal:
        if (size <= 4)
            return uint4(FindResource<RWTexture2DArray<uint>>(surface)[texel], 0, 0, 0);
        if (size == 8)
            return JoinHalves(FindResource<RWTexture2DArray<uint4>>(surface)[texel]);
        return FindResource<RWTexture2DArray<uint4>>(surface)[texel];
    default:
        if (size <= 4)
            return uint4(FindResource<RWTexture2DArray<uint>>(surface)[texel], 0, 0, 0);
        if (size == 8)
            return uint4(FindResource<RWTexture2DArray<uint2>>(surface)[texel], 0, 0);
        return FindResource<RWTexture2DArray<uint4>>(surface)[texel];
    }
}

void WriteLine(uint64_t surface, int texel, uint4 words, uint32_t size)
{
    __target_switch
    {
    case cuda:
        if (size == 1)
            FindResource<RWTexture1D<uint8_t>>(surface)[texel] = uint8_t(words.x);
        else if (size == 2)
            FindResource<RWTexture1D<uint16_t>>(surface)[texel] = uint16_t(words.x);
        else if (size == 4)
            FindResource<RWTexture1D<uint>>(surface)[texel] = words.x;
        else if (size == 8)
            FindResource<RWTexture1D<uint2>>(surface)[texel] = words.xy;
        else
            FindResource<RWTexture1D<uint4>>(surface)[texel] = words;
    case metal:
        WriteImage(surface, int2(texel, 0), words, size);
        break;
    default:
        if (size <= 4)
            FindResource<RWTexture1D<uint>>(surface)[texel] = words.x;
        else if (size == 8)
            FindResource<RWTexture1D<uint2>>(surface)[texel] = words.xy;
        else
            FindResource<RWTexture1D<uint4>>(surface)[texel] = words;
    }
}

void WriteImage(uint64_t surface, int2 texel, uint4 words, uint32_t size)
{
    __target_switch
    {
    case cuda:
        if (size == 1)
            FindResource<RWTexture2D<uint8_t>>(surface)[texel] = uint8_t(words.x);
        else if (size == 2)
            FindResource<RWTexture2D<uint16_t>>(surface)[texel] = uint16_t(words.x);
        else if (size == 4)
            FindResource<RWTexture2D<uint>>(surface)[texel] = words.x;
        else if (size == 8)
            FindResource<RWTexture2D<uint2>>(surface)[texel] = words.xy;
        else
            FindResource<RWTexture2D<uint4>>(surface)[texel] = words;
    case metal:
        if (size <= 4)
            FindResource<RWTexture2D<uint>>(surface)[texel] = words.x;
        else if (size == 8)
            FindResource<RWTexture2D<uint4>>(surface)[texel] = SplitHalves(words.xy);
        else
            FindResource<RWTexture2D<uint4>>(surface)[texel] = words;
        break;
    default:
        if (size <= 4)
            FindResource<RWTexture2D<uint>>(surface)[texel] = words.x;
        else if (size == 8)
            FindResource<RWTexture2D<uint2>>(surface)[texel] = words.xy;
        else
            FindResource<RWTexture2D<uint4>>(surface)[texel] = words;
    }
}

void WriteVolume(uint64_t surface, int3 texel, uint4 words, uint32_t size)
{
    __target_switch
    {
    case cuda:
        if (size == 1)
            FindResource<RWTexture3D<uint8_t>>(surface)[texel] = uint8_t(words.x);
        else if (size == 2)
            FindResource<RWTexture3D<uint16_t>>(surface)[texel] = uint16_t(words.x);
        else if (size == 4)
            FindResource<RWTexture3D<uint>>(surface)[texel] = words.x;
        else if (size == 8)
            FindResource<RWTexture3D<uint2>>(surface)[texel] = words.xy;
        else
            FindResource<RWTexture3D<uint4>>(surface)[texel] = words;
    case metal:
        if (size <= 4)
            FindResource<RWTexture3D<uint>>(surface)[texel] = words.x;
        else if (size == 8)
            FindResource<RWTexture3D<uint4>>(surface)[texel] = SplitHalves(words.xy);
        else
            FindResource<RWTexture3D<uint4>>(surface)[texel] = words;
        break;
    default:
        if (size <= 4)
            FindResource<RWTexture3D<uint>>(surface)[texel] = words.x;
        else if (size == 8)
            FindResource<RWTexture3D<uint2>>(surface)[texel] = words.xy;
        else
            FindResource<RWTexture3D<uint4>>(surface)[texel] = words;
    }
}

void WriteFaces(uint64_t surface, int3 texel, uint4 words, uint32_t size)
{
    __target_switch
    {
    case cuda:
        if (size == 1)
            FindResource<RWTexture2DArray<uint8_t>>(surface)[texel] = uint8_t(words.x);
        else if (size == 2)
            FindResource<RWTexture2DArray<uint16_t>>(surface)[texel] = uint16_t(words.x);
        else if (size == 4)
            FindResource<RWTexture2DArray<uint>>(surface)[texel] = words.x;
        else if (size == 8)
            FindResource<RWTexture2DArray<uint2>>(surface)[texel] = words.xy;
        else
            FindResource<RWTexture2DArray<uint4>>(surface)[texel] = words;
    case metal:
        if (size <= 4)
            FindResource<RWTexture2DArray<uint>>(surface)[texel] = words.x;
        else if (size == 8)
            FindResource<RWTexture2DArray<uint4>>(surface)[texel] = SplitHalves(words.xy);
        else
            FindResource<RWTexture2DArray<uint4>>(surface)[texel] = words;
        break;
    default:
        if (size <= 4)
            FindResource<RWTexture2DArray<uint>>(surface)[texel] = words.x;
        else if (size == 8)
            FindResource<RWTexture2DArray<uint2>>(surface)[texel] = words.xy;
        else
            FindResource<RWTexture2DArray<uint4>>(surface)[texel] = words;
    }
}

}  // namespace chrono_compute

// SPDX-License-Identifier: BSD-3-Clause

typedef unsigned long long CUtexObject;
typedef unsigned long long CUsurfObject;

#define SLANG_CUDA_BOUNDARY_MODE 0

#define DRIVER_TEXTURE_READ(name)                                                                  \
    template <typename T, typename... Coordinates>                                                 \
    inline T name(CUtexObject, const Coordinates&...)                                              \
    {                                                                                              \
        return T{};                                                                                \
    }

#define DRIVER_TEXTURE_WRITE(name)                                                                 \
    template <typename T, typename... Coordinates>                                                 \
    inline void name(const T&, CUsurfObject, const Coordinates&...)                                \
    {                                                                                              \
    }

DRIVER_TEXTURE_READ(tex1DLod)
DRIVER_TEXTURE_READ(tex2DLod)
DRIVER_TEXTURE_READ(tex3DLod)
DRIVER_TEXTURE_READ(texCubemapLod)
DRIVER_TEXTURE_READ(tex1DGrad)
DRIVER_TEXTURE_READ(tex2DGrad)
DRIVER_TEXTURE_READ(tex3DGrad)
DRIVER_TEXTURE_READ(texCubemapGrad)
DRIVER_TEXTURE_READ(tex1Dfetch_int)
DRIVER_TEXTURE_READ(tex2Dfetch_int)
DRIVER_TEXTURE_READ(tex3Dfetch_int)
DRIVER_TEXTURE_READ(surf1Dread)
DRIVER_TEXTURE_READ(surf2Dread)
DRIVER_TEXTURE_READ(surf2DLayeredread)
DRIVER_TEXTURE_READ(surf3Dread)
DRIVER_TEXTURE_WRITE(surf1Dwrite)
DRIVER_TEXTURE_WRITE(surf2Dwrite)
DRIVER_TEXTURE_WRITE(surf2DLayeredwrite)
DRIVER_TEXTURE_WRITE(surf3Dwrite)

#undef DRIVER_TEXTURE_READ
#undef DRIVER_TEXTURE_WRITE

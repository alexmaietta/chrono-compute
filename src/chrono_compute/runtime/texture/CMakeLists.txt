# SPDX-License-Identifier: BSD-3-Clause
target_sources(
    chrono_compute
    PRIVATE
        Mips.cpp
        TexelStorage.cpp
        TexelStorage.h
        Texels.cpp
        Texels.h
        Texture.cpp
        TextureCopies.cpp
        TextureDimensions.cpp
    PUBLIC
        FILE_SET HEADERS
            FILES
                SrgbCurve.h
                Texture.h
                CubeSampling.slang
                Texels.slang
                TextureFiltering.slang
                TextureHandles.slang
                TextureSampling.slang
                TextureSurfaces.slang
                TextureViews.slang
)
chrono_compute_add_kernels(
    chrono_compute
    SOURCE kernels/DecodeBlocks.slang
    NAMESPACE chrono_compute
)
chrono_compute_add_kernels(
    chrono_compute
    SOURCE kernels/GenerateMips.slang
    NAMESPACE chrono_compute
)

# SPDX-License-Identifier: BSD-3-Clause
target_sources(
    chrono_compute
    PUBLIC
        FILE_SET HEADERS
            FILES
                Decompositions.slang
                DoubleFloat.slang
                DoubleFloatExponentials.slang
                ErrorFunctions.slang
                Jet.slang
                Matrices.slang
                Rotations.slang
                Scalars.slang
                Vectors.slang
)

add_subdirectory(random)
add_subdirectory(noise)

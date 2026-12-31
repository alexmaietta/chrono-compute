# SPDX-License-Identifier: BSD-3-Clause
target_sources(
    chrono_compute
    PRIVATE
        CpuBackend.cpp
        CpuBackend.h
        CpuBlocks.cpp
        CpuBlocks.h
        CpuBuffer.cpp
        CpuBuffer.h
        CpuCommandList.cpp
        CpuCommandList.h
        CpuCompiler.cpp
        CpuCompiler.h
        CpuDevice.cpp
        CpuDevice.h
        CpuFence.cpp
        CpuFence.h
        CpuFiber.cpp
        CpuFiber.h
        CpuKernel.cpp
        CpuKernel.h
        CpuModule.cpp
        CpuModule.h
        CpuPool.cpp
        CpuPool.h
        CpuQueue.cpp
        CpuQueue.h
        CpuSource.h
        CpuTimestamp.cpp
        CpuTimestamp.h
    PUBLIC
        FILE_SET HEADERS
            FILES
                ../prelude/Half.cuh
                ../prelude/Matrices.cuh
                ../prelude/PackedNames.cuh
                ../prelude/Platform.cuh
                ../prelude/Scalars.cuh
                ../prelude/Vectors.cuh
                prelude/CpuBuiltins.h
                prelude/CpuGroupLaunch.h
                prelude/CpuGroups.h
                prelude/CpuPrelude.h
                prelude/CpuTextures.h
)
chrono_compute_embed_sources(
    chrono_compute
    HEADER EmbeddedCpuPrelude.h
    VARIABLE embedded_cpu_prelude
    BASE_DIR "${PROJECT_SOURCE_DIR}/src"
    FILES
        chrono_compute/runtime/backends/cpu/prelude/CpuBuiltins.h
        chrono_compute/runtime/backends/cpu/prelude/CpuGroupLaunch.h
        chrono_compute/runtime/backends/cpu/prelude/CpuGroups.h
        chrono_compute/runtime/backends/cpu/prelude/CpuPrelude.h
        chrono_compute/runtime/backends/cpu/prelude/CpuTextures.h
        chrono_compute/runtime/backends/prelude/Half.cuh
        chrono_compute/runtime/backends/prelude/Matrices.cuh
        chrono_compute/runtime/backends/prelude/PackedNames.cuh
        chrono_compute/runtime/backends/prelude/Platform.cuh
        chrono_compute/runtime/backends/prelude/Scalars.cuh
        chrono_compute/runtime/backends/prelude/Vectors.cuh
)
list(
    JOIN
    chrono_compute_cpu_kernel_options
    " "
    joined_cpu_kernel_options
)
set_source_files_properties(
    CpuCompiler.cpp
    TARGET_DIRECTORY chrono_compute
    PROPERTIES
        COMPILE_DEFINITIONS
            "CHRONO_COMPUTE_CPU_KERNEL_OPTIONS=\"${joined_cpu_kernel_options}\""
)

# SPDX-License-Identifier: BSD-3-Clause
target_sources(
    chrono_compute
    PRIVATE
        CudaBackend.cpp
        CudaBackend.h
        DriverApi.cpp
        DriverApi.h
        DriverBackend.cpp
        DriverBackend.h
        DriverBuffer.cpp
        DriverBuffer.h
        DriverCommandList.cpp
        DriverCommandList.h
        DriverCompiler.cpp
        DriverCompiler.h
        DriverContext.cpp
        DriverContext.h
        DriverCounter.cpp
        DriverCounter.h
        DriverDevice.cpp
        DriverDevice.h
        DriverEvent.cpp
        DriverEvent.h
        DriverFence.cpp
        DriverFence.h
        DriverGraph.cpp
        DriverGraph.h
        DriverInterop.cpp
        DriverInterop.h
        DriverKernel.cpp
        DriverKernel.h
        DriverModule.cpp
        DriverOrder.cpp
        DriverModule.h
        DriverQueue.cpp
        DriverQueue.h
        DriverSampledTexture.cpp
        DriverSampledTexture.h
        DriverStorageTexture.cpp
        DriverStorageTexture.h
        DriverTexture.cpp
        DriverTexture.h
        DriverTimestamp.cpp
        DriverTimestamp.h
        HipBackend.cpp
        HipBackend.h
        Hiprtc.cpp
        Hiprtc.h
        Nvrtc.cpp
        Nvrtc.h
        RtcLibrary.cpp
        RtcLibrary.h
        ScopedContext.cpp
        ScopedContext.h
)
chrono_compute_embed_text(
    chrono_compute
    HEADER DriverPrelude.h
    VARIABLE driver_prelude
    BASE_DIR "${CMAKE_CURRENT_SOURCE_DIR}/.."
    FILES
        prelude/Platform.cuh
        cuda_hip/prelude/DriverHalf.cuh
        prelude/Half.cuh
        prelude/Vectors.cuh
        prelude/Matrices.cuh
        prelude/Scalars.cuh
        cuda_hip/prelude/DriverThreads.cuh
        cuda_hip/prelude/DriverTextures.cuh
        prelude/PackedNames.cuh
)
chrono_compute_embed_text(
    chrono_compute
    HEADER DriverGraphKernels.h
    VARIABLE driver_graph_kernels
    BASE_DIR "${CMAKE_CURRENT_SOURCE_DIR}/kernels"
    FILES DriverGraph.cuh
)

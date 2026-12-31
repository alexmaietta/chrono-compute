# SPDX-License-Identifier: BSD-3-Clause
target_sources(
    chrono_compute
    PRIVATE
        Cpu.cpp
        Cuda.cpp
        Vulkan.cpp
    PUBLIC
        FILE_SET HEADERS
            FILES
                Cpu.h
                Cuda.h
                Vulkan.h
)

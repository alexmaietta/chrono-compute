# SPDX-License-Identifier: BSD-3-Clause
target_sources(
    chrono_compute
    PRIVATE
        Swapchain.cpp
    PUBLIC
        FILE_SET HEADERS
        FILES
            Swapchain.h
)

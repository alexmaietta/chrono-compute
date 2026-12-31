# SPDX-License-Identifier: BSD-3-Clause
target_sources(
    chrono_compute
    PRIVATE
        Nvtx.cpp
        ProfileReport.cpp
        ProfileSinks.cpp
        ProfileTrace.cpp
        ProfileZones.cpp
        Profiler.cpp
        ProfilerState.h
        Roctx.cpp
    PUBLIC
        FILE_SET HEADERS
            FILES
                Nvtx.h
                ProfileReport.h
                ProfileTrace.h
                ProfileZones.h
                Profiler.h
                Roctx.h
)

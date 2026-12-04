# SPDX-License-Identifier: BSD-3-Clause
target_sources(
    _chrono_compute
    PRIVATE
        frame.cpp
        profiler.cpp
        record.cpp
        report.cpp
        sink.cpp
        trace.cpp
        track.cpp
        zone.cpp
)
target_link_libraries(_chrono_compute PRIVATE chrono_compute::profiler)

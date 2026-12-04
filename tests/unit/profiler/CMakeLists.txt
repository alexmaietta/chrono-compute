# SPDX-License-Identifier: BSD-3-Clause
chrono_compute_test(
    chrono_compute_profiler_tests
    LINK
        chrono_compute::profiler
        chrono_compute::util
        chrono_compute::json
    SOURCES
        capi_c.c
        utest_profiler_capi.cpp
        utest_profiler_frame.cpp
        utest_profiler_record.cpp
        utest_profiler_report.cpp
        utest_profiler_sink.cpp
        utest_profiler_trace.cpp
        utest_profiler_track.cpp
        utest_profiler_zone.cpp
)

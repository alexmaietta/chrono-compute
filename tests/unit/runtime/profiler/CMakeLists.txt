# SPDX-License-Identifier: BSD-3-Clause
chrono_compute_add_test(
    utest_PROFILER
    LIBRARIES
        chrono_compute
        GTest::gmock
        nlohmann_json::nlohmann_json
    SOURCES
        utest_PROFILER_profile_report.cpp
        utest_PROFILER_profile_sinks.cpp
        utest_PROFILER_profile_trace.cpp
        utest_PROFILER_profile_zones.cpp
        utest_PROFILER_profile_zones_disabled.cpp
        utest_PROFILER_profiler.cpp
)

add_library(chrono_compute_nvtx_tool MODULE nvtx_tool.cpp)
target_link_libraries(chrono_compute_nvtx_tool PRIVATE chrono_compute_warnings)

chrono_compute_add_test(
    utest_PROFILER_nvtx
    LIBRARIES
        chrono_compute
        GTest::gmock
    SOURCES
        utest_PROFILER_nvtx.cpp
)
add_dependencies(utest_PROFILER_nvtx chrono_compute_nvtx_tool)
target_compile_definitions(
    utest_PROFILER_nvtx
    PRIVATE
        "CHRONO_COMPUTE_TEST_LIBRARY=\"$<TARGET_FILE:chrono_compute>\""
        "CHRONO_COMPUTE_TEST_NVTX_TOOL=\"$<TARGET_FILE:chrono_compute_nvtx_tool>\""
)

add_library(chrono_compute_roctx_tool MODULE roctx_tool.cpp)
set_target_properties(
    chrono_compute_roctx_tool
    PROPERTIES
        OUTPUT_NAME
            rocprofiler-sdk-roctx
)
target_link_libraries(chrono_compute_roctx_tool PRIVATE chrono_compute_warnings)

chrono_compute_add_test(
    utest_PROFILER_roctx
    LIBRARIES
        chrono_compute
    SOURCES
        utest_PROFILER_roctx.cpp
)
add_dependencies(utest_PROFILER_roctx chrono_compute_roctx_tool)
target_compile_definitions(
    utest_PROFILER_roctx
    PRIVATE
        "CHRONO_COMPUTE_TEST_ROCTX_TOOL=\"$<TARGET_FILE:chrono_compute_roctx_tool>\""
)

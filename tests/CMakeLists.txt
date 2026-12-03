# SPDX-License-Identifier: BSD-3-Clause
function(chrono_compute_test name)
    cmake_parse_arguments(PARSE_ARGV 1 ARG "" "" "SOURCES;LINK;ARGS")
    add_executable(${name} ${ARG_SOURCES})
    target_link_libraries(
        ${name}
        PRIVATE
            ${ARG_LINK}
            GTest::gtest_main
    )
    target_include_directories(${name} PRIVATE "${PROJECT_SOURCE_DIR}/tests")

    chrono_compute_warnings(${name})
    chrono_compute_coverage(${name})
    add_test(
        NAME ${name}
        COMMAND
            ${name} ${ARG_ARGS}
    )
endfunction()

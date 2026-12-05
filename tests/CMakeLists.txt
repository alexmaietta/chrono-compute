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
    set_tests_properties(
        ${name}
        PROPERTIES
            TIMEOUT
                ${CHRONO_COMPUTE_TEST_TIMEOUT_SECONDS}
            ENVIRONMENT
                "${CHRONO_COMPUTE_TEST_ENVIRONMENT}"
    )
endfunction()

add_subdirectory(unit)

if(CHRONO_COMPUTE_INSTALL)
    add_test(
        NAME chrono_compute_install
        COMMAND
            "${CMAKE_COMMAND}" "-DBUILD=${PROJECT_BINARY_DIR}" "-DGENERATOR=${CMAKE_GENERATOR}"
            "-DPREFIX=${PROJECT_BINARY_DIR}/install_check/prefix"
            "-DSOURCE=${CMAKE_CURRENT_SOURCE_DIR}/install"
            "-DWORK=${PROJECT_BINARY_DIR}/install_check/build" "-DVERSION=${PROJECT_VERSION}" -P
            "${CMAKE_CURRENT_SOURCE_DIR}/install/run.cmake"
    )
endif()

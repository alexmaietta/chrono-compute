# SPDX-License-Identifier: BSD-3-Clause
if(CMAKE_SCRIPT_MODE_FILE)
    function(git result)
        execute_process(
            COMMAND
                git -c safe.directory=* -C "${SOURCE}" ${ARGN}
            OUTPUT_VARIABLE output
            OUTPUT_STRIP_TRAILING_WHITESPACE
            RESULT_VARIABLE failed
            ERROR_QUIET
        )
        if(failed)
            set(output "")
        endif()
        set(${result} "${output}" PARENT_SCOPE)
    endfunction()

    git(sha
        rev-parse
        --short=12
        HEAD
    )
    git(commit_date
        log
        -1
        --format=%cs
    )
    git(changes
        status
        --porcelain
        --untracked-files=no
    )
    if(sha STREQUAL "")
        set(sha "unknown")
    endif()
    if(changes STREQUAL "")
        set(modified false)
    else()
        set(modified true)
    endif()

    string(
        REGEX MATCH
        "^([0-9]+)\\.([0-9]+)\\.([0-9]+)"
        release
        "${VERSION}"
    )
    set(key "#define CHRONO_COMPUTE_BUILD_KEY \"${VERSION} ${sha} ${modified}\"")
    if(EXISTS "${OUTPUT}")
        file(READ "${OUTPUT}" old)
        string(
            FIND "${old}"
            "${key}\n"
            found
        )
        if(found EQUAL 0)
            return()
        endif()
    endif()

    string(TIMESTAMP built "%Y-%m-%dT%H:%M:%SZ" UTC)
    file(
        WRITE "${OUTPUT}"
        "${key}\n"
        "#define CHRONO_COMPUTE_VERSION_MAJOR ${CMAKE_MATCH_1}\n"
        "#define CHRONO_COMPUTE_VERSION_MINOR ${CMAKE_MATCH_2}\n"
        "#define CHRONO_COMPUTE_VERSION_PATCH ${CMAKE_MATCH_3}\n"
        "#define CHRONO_COMPUTE_VERSION_FULL \"${VERSION}\"\n"
        "#define CHRONO_COMPUTE_GIT_SHA \"${sha}\"\n"
        "#define CHRONO_COMPUTE_GIT_MODIFIED ${modified}\n"
        "#define CHRONO_COMPUTE_COMMIT_DATE \"${commit_date}\"\n"
        "#define CHRONO_COMPUTE_BUILD_DATE \"${built}\"\n"
    )
    return()
endif()

include_guard(GLOBAL)

function(chrono_compute_add_build_info target)
    set(output "${CMAKE_CURRENT_BINARY_DIR}/build_info.h")
    add_custom_target(
        ${target}_build_info
        COMMAND
            "${CMAKE_COMMAND}" "-DSOURCE=${PROJECT_SOURCE_DIR}" "-DOUTPUT=${output}"
            "-DVERSION=${chrono_compute_version}" -P "${CMAKE_CURRENT_FUNCTION_LIST_FILE}"
        BYPRODUCTS
            "${output}"
        VERBATIM
    )
    add_dependencies(
        ${target}
        ${target}_build_info
    )
    target_include_directories(
        ${target}
        PRIVATE
            "${CMAKE_CURRENT_BINARY_DIR}"
    )
endfunction()

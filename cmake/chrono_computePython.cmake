# SPDX-License-Identifier: BSD-3-Clause
function(chrono_compute_add_python_module target)
    if(NOT COMMAND nanobind_add_module)
        message(
            FATAL_ERROR
            "chrono_compute_add_python_module(${target}) builds on nanobind, so find_package(nanobind) first"
        )
    endif()

    nanobind_add_module(
        ${target}
        STABLE_ABI
        FREE_THREADED
        NB_STATIC
        NB_DOMAIN
        chrono_compute
        NB_SUPPRESS_WARNINGS
        ${ARGN}
    )
    target_link_libraries(${target} PRIVATE chrono_compute::nanobind)
endfunction()

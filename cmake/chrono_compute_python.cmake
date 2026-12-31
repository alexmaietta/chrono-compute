# SPDX-License-Identifier: BSD-3-Clause
include_guard(GLOBAL)
function(chrono_compute_add_python_module target)
    nanobind_add_module(${target} STABLE_ABI NB_SUPPRESS_WARNINGS NB_DOMAIN chrono_compute ${ARGN})
    target_link_libraries(${target} PRIVATE chrono_compute::python_headers)
endfunction()

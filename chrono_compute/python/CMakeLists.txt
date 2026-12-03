# SPDX-License-Identifier: BSD-3-Clause
set(CHRONO_COMPUTE_PYTHON_DIR "${PROJECT_BINARY_DIR}/python")
set(chrono_compute_package_dir "${CHRONO_COMPUTE_PYTHON_DIR}/chrono_compute")

nanobind_add_module(
    _chrono_compute
    STABLE_ABI
    FREE_THREADED
    NB_STATIC
    NB_DOMAIN
    chrono_compute
    NB_SUPPRESS_WARNINGS
    src/module.cpp
)
target_compile_definitions(
    _chrono_compute
    PRIVATE
        "CHRONO_COMPUTE_PYTHON_VERSION=\"${CHRONO_COMPUTE_VERSION}\""
)
set_target_properties(
    _chrono_compute
    PROPERTIES
        LIBRARY_OUTPUT_DIRECTORY
            "$<1:${chrono_compute_package_dir}>"
)
chrono_compute_warnings(_chrono_compute)
chrono_compute_coverage(_chrono_compute)

file(
    GLOB chrono_compute_python_sources
    CONFIGURE_DEPENDS
    "${CMAKE_CURRENT_SOURCE_DIR}/chrono_compute/*.py"
    "${CMAKE_CURRENT_SOURCE_DIR}/chrono_compute/py.typed"
)
set(chrono_compute_python_copies "")
foreach(source IN LISTS chrono_compute_python_sources)
    get_filename_component(name "${source}" NAME)
    add_custom_command(
        OUTPUT
            "${chrono_compute_package_dir}/${name}"
        COMMAND
            "${CMAKE_COMMAND}" -E copy_if_different "${source}"
            "${chrono_compute_package_dir}/${name}"
        DEPENDS
            "${source}"
        VERBATIM
    )
    list(APPEND chrono_compute_python_copies "${chrono_compute_package_dir}/${name}")
endforeach()
add_custom_target(chrono_compute_python_package ALL DEPENDS ${chrono_compute_python_copies})
add_dependencies(_chrono_compute chrono_compute_python_package)

if(SKBUILD)
    install(TARGETS _chrono_compute LIBRARY DESTINATION chrono_compute)
    install(FILES ${chrono_compute_python_sources} DESTINATION chrono_compute)
endif()

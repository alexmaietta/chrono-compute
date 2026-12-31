# SPDX-License-Identifier: BSD-3-Clause
set(output "${CMAKE_BINARY_DIR}/python/chrono_compute")

add_library(chrono_compute_python_headers INTERFACE)
add_library(chrono_compute::python_headers ALIAS chrono_compute_python_headers)
set_target_properties(
    chrono_compute_python_headers
    PROPERTIES
        EXPORT_NAME
            python_headers
)
target_sources(
    chrono_compute_python_headers
    INTERFACE
        FILE_SET HEADERS
            BASE_DIRS
                "${CMAKE_CURRENT_SOURCE_DIR}/include"
            FILES
                include/chrono_compute/python/arguments.h
                include/chrono_compute/python/array_casters.h
                include/chrono_compute/python/arrays.h
                include/chrono_compute/python/properties.h
                include/chrono_compute/python/structures.h
                include/chrono_compute/python/value_casters.h
)
target_link_libraries(chrono_compute_python_headers INTERFACE chrono_compute)
install(
    TARGETS
        chrono_compute_python_headers
    EXPORT chrono_compute_python_targets
    FILE_SET HEADERS
        DESTINATION "${CMAKE_INSTALL_INCLUDEDIR}"
)
install(
    EXPORT chrono_compute_python_targets
    NAMESPACE chrono_compute::
    DESTINATION "${chrono_compute_package_dir}"
)
install(
    FILES
        "${PROJECT_SOURCE_DIR}/cmake/chrono_compute_python.cmake"
    DESTINATION "${chrono_compute_package_dir}"
)
include(chrono_compute_python)

file(
    RELATIVE_PATH
    library_directory
    "/chrono_compute"
    "/${CMAKE_INSTALL_LIBDIR}"
)

chrono_compute_add_python_module(
    chrono_compute_python
    src/bindings.cpp
    src/core.cpp
    src/types.cpp
    src/values/values.cpp
    src/values/classes.cpp
    src/values/arithmetic.cpp
    src/values/math.cpp
    src/profiler.cpp
    src/array/array.cpp
    src/array/dlpack.cpp
    src/array/host_values.cpp
    src/array/indexed_array.cpp
    src/array/tape.cpp
    src/autodiff.cpp
    src/optim.cpp
    src/device.cpp
    src/module.cpp
    src/utils.cpp
    src/bvh.cpp
    src/hash_grid.cpp
    src/collections.cpp
    src/memory.cpp
    src/mesh.cpp
    src/heightfield.cpp
    src/graphics.cpp
    src/display.cpp
    src/texture.cpp
    src/volume.cpp
    src/image.cpp
    src/interop/cpu.cpp
    src/interop/cuda.cpp
    src/interop/vulkan.cpp
)
target_include_directories(chrono_compute_python PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}/src")
target_link_libraries(chrono_compute_python PRIVATE chrono_compute_warnings)
set_target_properties(
    chrono_compute_python
    PROPERTIES
        OUTPUT_NAME
            _chrono_compute
        LIBRARY_OUTPUT_DIRECTORY
            "$<1:${output}>"
        INSTALL_RPATH
            "${chrono_compute_rpath_origin}/${library_directory}"
)
if(WIN32)
    add_custom_command(
        TARGET chrono_compute_python
        POST_BUILD
        COMMAND
            "${CMAKE_COMMAND}" -E make_directory "${output}/bin"
        COMMAND
            "${CMAKE_COMMAND}" -E copy_if_different $<TARGET_RUNTIME_DLLS:chrono_compute_python>
            "${output}/bin"
        COMMAND_EXPAND_LISTS
        VERBATIM
    )
endif()

file(
    GLOB package_files
    CONFIGURE_DEPENDS
    RELATIVE "${CMAKE_CURRENT_SOURCE_DIR}/chrono_compute"
    chrono_compute/*.py
    chrono_compute/py.typed
)
set(copies "")
foreach(package_file IN LISTS package_files)
    add_custom_command(
        OUTPUT
            "${output}/${package_file}"
        COMMAND
            "${CMAKE_COMMAND}" -E copy_if_different
            "${CMAKE_CURRENT_SOURCE_DIR}/chrono_compute/${package_file}" "${output}/${package_file}"
        DEPENDS
            "chrono_compute/${package_file}"
        VERBATIM
    )
    list(APPEND copies "${output}/${package_file}")
endforeach()
add_custom_target(chrono_compute_python_files ALL DEPENDS ${copies})

nanobind_add_stub(
    chrono_compute_python_stub
    MODULE chrono_compute._chrono_compute
    OUTPUT "${output}/_chrono_compute/__init__.pyi"
    PYTHON_PATH "${CMAKE_BINARY_DIR}/python"
    DEPENDS
        chrono_compute_python
        chrono_compute_python_files
)
foreach(
    submodule
    IN
    ITEMS
        _types
        _values
        _autodiff
        _optim
        _utils
        _image
        _graphics
        _display
        _cpu
        _cuda
        _vulkan
)
    nanobind_add_stub(
        chrono_compute_python_stub${submodule}
        MODULE chrono_compute._chrono_compute.${submodule}
        OUTPUT "${output}/_chrono_compute/${submodule}.pyi"
        PYTHON_PATH "${CMAKE_BINARY_DIR}/python"
        DEPENDS
            chrono_compute_python
            chrono_compute_python_files
    )
    add_dependencies(chrono_compute_python_stub chrono_compute_python_stub${submodule})
endforeach()

if(SKBUILD)
    install(
        TARGETS
            chrono_compute_python
        LIBRARY
            DESTINATION chrono_compute
            COMPONENT python
    )
    install(DIRECTORY "${output}/_chrono_compute" DESTINATION chrono_compute COMPONENT python)
    foreach(package_file IN LISTS package_files)
        install(FILES "chrono_compute/${package_file}" DESTINATION chrono_compute COMPONENT python)
    endforeach()
endif()

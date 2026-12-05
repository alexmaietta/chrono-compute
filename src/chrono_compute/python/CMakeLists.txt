# SPDX-License-Identifier: BSD-3-Clause
set(chrono_compute_python_modules
    util
    profiler
    device
    tensor
)

if(CMAKE_CURRENT_SOURCE_DIR STREQUAL CMAKE_SOURCE_DIR)
    cmake_minimum_required(VERSION 3.26)
    project(chrono_compute_python LANGUAGES CXX)
    set(CMAKE_CXX_STANDARD 17)
    set(CMAKE_CXX_STANDARD_REQUIRED ON)
    set(CMAKE_CXX_EXTENSIONS OFF)
    include("${CMAKE_CURRENT_SOURCE_DIR}/../../../cmake/ChronoComputeLibraries.cmake")
    include("${CMAKE_CURRENT_SOURCE_DIR}/../../../cmake/third_party/nanobind.cmake")
    find_package(
        chrono_compute
        "${SKBUILD_PROJECT_VERSION}"
        EXACT
        REQUIRED
        COMPONENTS
            ${chrono_compute_python_modules}
            nanobind
    )
    set(chrono_compute_python_version "${SKBUILD_PROJECT_VERSION_FULL}")
else()
    set(chrono_compute_python_version "${CHRONO_COMPUTE_VERSION}")
endif()
set(CHRONO_COMPUTE_PYTHON_DIR "${PROJECT_BINARY_DIR}/python")
set(chrono_compute_package_dir "${CHRONO_COMPUTE_PYTHON_DIR}/chrono_compute")

chrono_compute_add_python_module(_chrono_compute src/module.cpp)
foreach(module IN LISTS chrono_compute_python_modules)
    add_subdirectory(src/${module})
endforeach()
target_compile_definitions(
    _chrono_compute
    PRIVATE
        "CHRONO_COMPUTE_PYTHON_VERSION=\"${chrono_compute_python_version}\""
)
target_link_libraries(_chrono_compute PRIVATE chrono_compute::fmt)
set_target_properties(
    _chrono_compute
    PROPERTIES
        LIBRARY_OUTPUT_DIRECTORY
            "$<1:${chrono_compute_package_dir}>"
        INSTALL_RPATH
            "$<IF:$<PLATFORM_ID:Darwin>,@loader_path,$ORIGIN>/../chrono_compute_libs/lib"
)
if(WIN32 AND NOT SKBUILD)
    add_custom_command(
        TARGET _chrono_compute
        POST_BUILD
        COMMAND
            "${CMAKE_COMMAND}" -E copy_if_different $<TARGET_RUNTIME_DLLS:_chrono_compute>
            $<TARGET_FILE_DIR:_chrono_compute>
        COMMAND_EXPAND_LISTS
    )
endif()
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

set(chrono_compute_stub_modules
    _chrono_compute
    ${chrono_compute_python_modules}
    device.cuda
    device.hip
    device.metal
    device.vulkan
)
set(chrono_compute_stub_files "")
foreach(stub IN LISTS chrono_compute_stub_modules)
    string(
        REPLACE "."
        "/"
        stub_path
        "${stub}"
    )
    set(stub_file "${stub_path}.pyi")
    foreach(other IN LISTS chrono_compute_stub_modules)
        string(
            FIND "${other}"
            "${stub}."
            child
        )
        if(child EQUAL 0)
            set(stub_file "${stub_path}/__init__.pyi")
        endif()
    endforeach()
    string(
        REPLACE "."
        "_"
        stub_target
        "${stub}"
    )
    nanobind_add_stub(
        chrono_compute_stub_${stub_target}
        MODULE chrono_compute.${stub}
        PYTHON_PATH "${CHRONO_COMPUTE_PYTHON_DIR}"
        OUTPUT "${chrono_compute_package_dir}/${stub_file}"
        DEPENDS
            _chrono_compute
            chrono_compute_python_package
    )
    list(APPEND chrono_compute_stub_files "${stub_file}")
endforeach()

if(CHRONO_COMPUTE_BUILD_TESTS)
    add_subdirectory("${PROJECT_SOURCE_DIR}/tests/python/consumer" consumer)
    add_test(
        NAME chrono_compute_python
        COMMAND
            "${Python_EXECUTABLE}" -m pytest -q -p no:cacheprovider
            "${PROJECT_SOURCE_DIR}/tests/python"
    )
    set_tests_properties(
        chrono_compute_python
        PROPERTIES
            TIMEOUT
                ${CHRONO_COMPUTE_TEST_TIMEOUT_SECONDS}
            ENVIRONMENT
                "PYTHONPATH=${CHRONO_COMPUTE_PYTHON_DIR};${CHRONO_COMPUTE_TEST_ENVIRONMENT}"
            LABELS
                python
    )
endif()

if(SKBUILD)
    install(TARGETS _chrono_compute LIBRARY DESTINATION chrono_compute)
    install(FILES ${chrono_compute_python_sources} DESTINATION chrono_compute)
    foreach(stub_file IN LISTS chrono_compute_stub_files)
        get_filename_component(stub_directory "chrono_compute/${stub_file}" DIRECTORY)
        install(FILES "${chrono_compute_package_dir}/${stub_file}" DESTINATION "${stub_directory}")
    endforeach()
endif()

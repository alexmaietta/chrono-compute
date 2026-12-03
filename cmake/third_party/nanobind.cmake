# SPDX-License-Identifier: BSD-3-Clause
if(CMAKE_VERSION VERSION_LESS 3.26)
    find_package(
        Python
        3.10
        REQUIRED
        COMPONENTS
            Interpreter
            Development.Module
    )
else()
    find_package(
        Python
        3.10
        REQUIRED
        COMPONENTS
            Interpreter
            Development.Module
        OPTIONAL_COMPONENTS
            Development.SABIModule
    )
endif()
execute_process(
    COMMAND
        "${Python_EXECUTABLE}" -m nanobind --cmake_dir
    OUTPUT_VARIABLE chrono_compute_nanobind_dir
    OUTPUT_STRIP_TRAILING_WHITESPACE
    RESULT_VARIABLE chrono_compute_nanobind_found
)
if(NOT chrono_compute_nanobind_found EQUAL 0)
    message(
        FATAL_ERROR
        "CHRONO_COMPUTE_BUILD_PYTHON needs nanobind in ${Python_EXECUTABLE}, "
        "install it with \"${Python_EXECUTABLE} -m pip install nanobind\""
    )
endif()
find_package(nanobind 3 CONFIG REQUIRED PATHS "${chrono_compute_nanobind_dir}" NO_DEFAULT_PATH)
unset(chrono_compute_nanobind_dir)
unset(chrono_compute_nanobind_found)

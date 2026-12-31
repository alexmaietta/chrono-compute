# SPDX-License-Identifier: BSD-3-Clause
add_test(
    NAME chrono_compute_python
    COMMAND
        "${Python_EXECUTABLE}" -m pytest -q -s -p no:cacheprovider "${CMAKE_CURRENT_SOURCE_DIR}"
)
set_tests_properties(
    chrono_compute_python
    PROPERTIES
        ENVIRONMENT
            "PYTHONPATH=${CMAKE_BINARY_DIR}/python;PYTHONDONTWRITEBYTECODE=1;CHRONO_COMPUTE_CACHE_PATH=${PROJECT_BINARY_DIR}/cache;VK_INSTANCE_LAYERS=VK_LAYER_KHRONOS_validation"
        FAIL_REGULAR_EXPRESSION
            "VUID-"
)

chrono_compute_add_python_module(chrono_compute_test_extension extension/extension.cpp)
target_link_libraries(chrono_compute_test_extension PRIVATE chrono_compute_warnings)
set_target_properties(
    chrono_compute_test_extension
    PROPERTIES
        LIBRARY_OUTPUT_DIRECTORY
            "$<1:${CMAKE_BINARY_DIR}/python>"
)
chrono_compute_copy_runtime_dlls(
    chrono_compute_test_extension
    "$<TARGET_FILE_DIR:chrono_compute_test_extension>"
    chrono_compute
)
nanobind_add_stub(
    chrono_compute_test_extension_stub
    MODULE chrono_compute_test_extension
    OUTPUT "${CMAKE_BINARY_DIR}/python/chrono_compute_test_extension.pyi"
    PYTHON_PATH "${CMAKE_BINARY_DIR}/python"
    DEPENDS
        chrono_compute_test_extension
        chrono_compute_python_stub
)

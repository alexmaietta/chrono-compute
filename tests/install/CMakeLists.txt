# SPDX-License-Identifier: BSD-3-Clause
cmake_minimum_required(VERSION 3.28)

project(chrono_compute_install_test LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

find_package(chrono_compute CONFIG REQUIRED)

add_executable(chrono_compute_install_test main.cpp)
target_link_libraries(chrono_compute_install_test PRIVATE chrono_compute::chrono_compute)
chrono_compute_add_kernels(chrono_compute_install_test SOURCE Double.slang NAMESPACE install_test)

enable_testing()
add_test(
    NAME chrono_compute_install_test
    COMMAND chrono_compute_install_test
)
if(WIN32)
    set_tests_properties(
        chrono_compute_install_test
        PROPERTIES
            ENVIRONMENT_MODIFICATION
                "PATH=path_list_prepend:$<TARGET_FILE_DIR:chrono_compute::chrono_compute>"
    )
endif()

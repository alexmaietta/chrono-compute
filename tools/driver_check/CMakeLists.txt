# SPDX-License-Identifier: BSD-3-Clause
add_executable(chrono_compute_driver_check main.cpp)
target_link_libraries(
    chrono_compute_driver_check
    PRIVATE
        chrono_compute
        chrono_compute_warnings
)

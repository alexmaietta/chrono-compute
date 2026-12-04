# SPDX-License-Identifier: BSD-3-Clause
chrono_compute_add_python_module(chrono_compute_consumer consumer.cpp)
target_link_libraries(chrono_compute_consumer PRIVATE chrono_compute::device)
set_target_properties(
    chrono_compute_consumer
    PROPERTIES
        LIBRARY_OUTPUT_DIRECTORY
            "$<1:${CHRONO_COMPUTE_PYTHON_DIR}>"
)
nanobind_add_stub(
    chrono_compute_consumer_stub
    MODULE chrono_compute_consumer
    PYTHON_PATH "${CHRONO_COMPUTE_PYTHON_DIR}"
    OUTPUT "${CHRONO_COMPUTE_PYTHON_DIR}/chrono_compute_consumer.pyi"
    DEPENDS
        chrono_compute_consumer
        _chrono_compute
        chrono_compute_python_package
)

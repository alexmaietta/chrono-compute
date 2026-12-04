# SPDX-License-Identifier: BSD-3-Clause
target_sources(
    _chrono_compute
    PRIVATE
        adapter.cpp
        buffer.cpp
        device.cpp
        entry_point.cpp
        graph.cpp
        launch.cpp
        operation.cpp
        queue.cpp
        runtime.cpp
)
target_link_libraries(_chrono_compute PRIVATE chrono_compute::device)

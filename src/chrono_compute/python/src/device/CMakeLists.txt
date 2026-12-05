# SPDX-License-Identifier: BSD-3-Clause
target_sources(
    _chrono_compute
    PRIVATE
        access.cpp
        adapter.cpp
        buffer.cpp
        device.cpp
        entry_point.cpp
        graph.cpp
        interop.cpp
        launch.cpp
        native.cpp
        operation.cpp
        queue.cpp
        runtime.cpp
        texture.cpp
)
target_link_libraries(_chrono_compute PRIVATE chrono_compute::device)

# SPDX-License-Identifier: BSD-3-Clause
target_sources(
    _chrono_compute
    PRIVATE
        environment.cpp
        error.cpp
        handle.cpp
        library.cpp
        log.cpp
        message.cpp
        retirement.cpp
        text.cpp
        util.cpp
        version.cpp
)
target_link_libraries(_chrono_compute PRIVATE chrono_compute::util)

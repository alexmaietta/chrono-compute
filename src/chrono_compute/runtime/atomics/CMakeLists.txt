# SPDX-License-Identifier: BSD-3-Clause
target_sources(
    chrono_compute
    PUBLIC
        FILE_SET HEADERS
            FILES
                AtomicElements.slang
                AtomicOperations.slang
                Atomics.slang
                ScatterLog.h
)

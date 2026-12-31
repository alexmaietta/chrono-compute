# SPDX-License-Identifier: BSD-3-Clause
target_sources(
    chrono_compute
    PUBLIC
        FILE_SET HEADERS
            FILES
                Distributions.slang
                Hash.slang
                Random.slang
                Warps.slang
)

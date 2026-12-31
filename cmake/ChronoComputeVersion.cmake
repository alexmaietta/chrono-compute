# SPDX-License-Identifier: BSD-3-Clause
file(READ "${CMAKE_CURRENT_LIST_DIR}/../VERSION" chrono_compute_version)
string(STRIP "${chrono_compute_version}" chrono_compute_version)
if(NOT chrono_compute_version MATCHES "^([0-9]+\\.[0-9]+\\.[0-9]+)((a|b|rc)[0-9]+)?$")
    message(
        FATAL_ERROR
        "VERSION holds \"${chrono_compute_version}\", which is not X.Y.Z, optionally followed by aN, bN or rcN"
    )
endif()
set(chrono_compute_release_version "${CMAKE_MATCH_1}")

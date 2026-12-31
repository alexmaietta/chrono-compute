# SPDX-License-Identifier: BSD-3-Clause
find_package(
    Python
    3.12
    REQUIRED
    COMPONENTS
        Interpreter
        Development.Module
    OPTIONAL_COMPONENTS
        Development.SABIModule
)

FetchContent_Declare(
    nanobind
    URL
        https://files.pythonhosted.org/packages/c7/1f/e28fae715401e8f57400e72aeaff4fde12046d31828164f34f61f0816da8/nanobind-3.1.0.tar.gz
    URL_HASH SHA256=6661e3dc1434d78781ccf7913442d90361dab395c3424efadb63bbb6ddea7ea3
)
set(NB_CREATE_INSTALL_RULES ON)
set(NB_INSTALL_DATADIR "${chrono_compute_nanobind_dir}")
FetchContent_MakeAvailable(nanobind)

install(
    FILES
        "${nanobind_SOURCE_DIR}/LICENSE"
    DESTINATION "${chrono_compute_license_dir}"
    RENAME nanobind.txt
)
install(
    FILES
        "${nanobind_SOURCE_DIR}/ext/robin_map/LICENSE"
    DESTINATION "${chrono_compute_license_dir}"
    RENAME robin_map.txt
)

# SPDX-License-Identifier: BSD-3-Clause
foreach(
    required
    BUILD
    PREFIX
    SOURCE
    WORK
    VERSION
    GENERATOR
)
    if(NOT DEFINED ${required})
        message(FATAL_ERROR "run.cmake needs -D${required}")
    endif()
endforeach()

file(
    REMOVE_RECURSE
    "${PREFIX}"
    "${WORK}"
)
execute_process(
    COMMAND
        "${CMAKE_COMMAND}" --install "${BUILD}" --prefix "${PREFIX}"
    COMMAND_ERROR_IS_FATAL ANY
    OUTPUT_QUIET
)
execute_process(
    COMMAND
        "${CMAKE_COMMAND}" -S "${SOURCE}" -B "${WORK}" -G "${GENERATOR}"
        "-DCMAKE_PREFIX_PATH=${PREFIX}" "-DCMAKE_BUILD_TYPE=Release"
        "-DCHRONO_COMPUTE_VERSION=${VERSION}"
    COMMAND_ERROR_IS_FATAL ANY
)
execute_process(
    COMMAND
        "${CMAKE_COMMAND}" --build "${WORK}"
    COMMAND_ERROR_IS_FATAL ANY
)

if(WIN32)
    set(ENV{PATH} "${PREFIX}/bin;$ENV{PATH}")
endif()
execute_process(COMMAND "${WORK}/consumer" COMMAND_ERROR_IS_FATAL ANY)
if(EXISTS "${WORK}/pkg_config_consumer" OR EXISTS "${WORK}/pkg_config_consumer.exe")
    execute_process(COMMAND "${WORK}/pkg_config_consumer" COMMAND_ERROR_IS_FATAL ANY)
endif()

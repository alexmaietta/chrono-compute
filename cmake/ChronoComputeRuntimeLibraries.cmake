# SPDX-License-Identifier: BSD-3-Clause
include_guard(GLOBAL)
function(chrono_compute_copy_runtime_dlls target folder)
    if(NOT WIN32)
        return()
    endif()

    set(dlls "")
    foreach(dependent IN LISTS target ARGN)
        list(APPEND dlls "$<TARGET_RUNTIME_DLLS:${dependent}>")
    endforeach()

    add_custom_command(
        TARGET ${target}
        POST_BUILD
        COMMAND
            "${CMAKE_COMMAND}" -E make_directory "${folder}"
        COMMAND
            "${CMAKE_COMMAND}" -E copy_if_different ${dlls} "${folder}"
        COMMAND_EXPAND_LISTS
        VERBATIM
    )
endfunction()

# SPDX-License-Identifier: BSD-3-Clause
add_executable(chrono_compute_kernel_compiler main.cpp)
add_executable(chrono_compute::kernel_compiler ALIAS chrono_compute_kernel_compiler)
target_link_libraries(
    chrono_compute_kernel_compiler
    PRIVATE
        chrono_compute_compiler
        chrono_compute_warnings
)
file(
    RELATIVE_PATH
    library_directory
    "/${CMAKE_INSTALL_BINDIR}"
    "/${CMAKE_INSTALL_LIBDIR}"
)
set_target_properties(
    chrono_compute_kernel_compiler
    PROPERTIES
        EXPORT_NAME
            kernel_compiler
        INSTALL_RPATH
            "${chrono_compute_rpath_origin}/${library_directory}"
)
if(WIN32)
    add_custom_command(
        TARGET chrono_compute_kernel_compiler
        POST_BUILD
        COMMAND
            "${CMAKE_COMMAND}" -E copy_if_different
            $<TARGET_RUNTIME_DLLS:chrono_compute_kernel_compiler>
            $<TARGET_FILE_DIR:chrono_compute_kernel_compiler>
        COMMAND_EXPAND_LISTS
    )
endif()

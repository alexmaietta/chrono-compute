# SPDX-License-Identifier: BSD-3-Clause
add_executable(
    chrono_compute_kernel_compiler
    compile.cpp
    compile.h
    emit.cpp
    emit.h
    main.cpp
    request.cpp
    request.h
    targets.cpp
    targets.h
)
target_link_libraries(
    chrono_compute_kernel_compiler
    PRIVATE
        chrono_compute::device
        chrono_compute::fmt
        slang::slang
)
set_target_properties(
    chrono_compute_kernel_compiler
    PROPERTIES
        EXPORT_NAME
            kernel_compiler
        INSTALL_RPATH
            "$<IF:$<PLATFORM_ID:Darwin>,@loader_path,$ORIGIN>/../${CMAKE_INSTALL_LIBDIR}"
)
chrono_compute_warnings(chrono_compute_kernel_compiler)
chrono_compute_coverage(chrono_compute_kernel_compiler)
add_executable(chrono_compute::kernel_compiler ALIAS chrono_compute_kernel_compiler)

if(WIN32)
    add_custom_command(
        TARGET chrono_compute_kernel_compiler
        POST_BUILD
        COMMAND
            "${CMAKE_COMMAND}" -E copy_if_different
            $<TARGET_RUNTIME_DLLS:chrono_compute_kernel_compiler> ${CHRONO_COMPUTE_SLANG_RUNTIME}
            "$<TARGET_FILE_DIR:chrono_compute_kernel_compiler>"
        COMMAND_EXPAND_LISTS
    )
endif()

if(CHRONO_COMPUTE_INSTALL)
    install(
        TARGETS
            chrono_compute_kernel_compiler
        EXPORT chrono_compute_targets
        RUNTIME
            DESTINATION "${CMAKE_INSTALL_BINDIR}"
    )
endif()

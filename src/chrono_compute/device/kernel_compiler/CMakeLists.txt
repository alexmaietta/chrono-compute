# SPDX-License-Identifier: BSD-3-Clause
add_library(
    chrono_compute_kernel_compiler_core
    STATIC
    compile.cpp
    compile.h
    emit.cpp
    emit.h
    host_code.cpp
    host_code.h
    merge.cpp
    merge.h
    module.h
    reflect.cpp
    reflect.h
    request.cpp
    request.h
    targets.cpp
    targets.h
)
target_include_directories(chrono_compute_kernel_compiler_core PUBLIC "${CMAKE_CURRENT_SOURCE_DIR}")
target_link_libraries(
    chrono_compute_kernel_compiler_core
    PUBLIC
        chrono_compute::device
        chrono_compute::fmt
        slang::slang
)
chrono_compute_warnings(chrono_compute_kernel_compiler_core)
chrono_compute_coverage(chrono_compute_kernel_compiler_core)

add_executable(chrono_compute_kernel_compiler main.cpp)
target_link_libraries(chrono_compute_kernel_compiler PRIVATE chrono_compute_kernel_compiler_core)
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
chrono_compute_copy_slang_runtime(chrono_compute_kernel_compiler)
add_executable(chrono_compute::kernel_compiler ALIAS chrono_compute_kernel_compiler)

if(CHRONO_COMPUTE_INSTALL)
    install(
        TARGETS
            chrono_compute_kernel_compiler
        EXPORT chrono_compute_targets
        RUNTIME
            DESTINATION "${CMAKE_INSTALL_BINDIR}"
    )
endif()

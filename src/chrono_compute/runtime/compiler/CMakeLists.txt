# SPDX-License-Identifier: BSD-3-Clause
add_library(chrono_compute_compiler STATIC)
target_sources(
    chrono_compute_compiler
    PRIVATE
        ../backends/cpu/CpuSource.cpp
        DerivedSource.cpp
        KernelCodeWriter.cpp
        KernelCodeWriter.h
        KernelReflection.cpp
        KernelWriter.cpp
        ProgramCompiler.cpp
        ProgramCompiler.h
        SlangCompiler.cpp
        SlangSession.cpp
        SlangSession.h
)
target_include_directories(
    chrono_compute_compiler
    PUBLIC
        "${PROJECT_SOURCE_DIR}/src"
)
target_link_libraries(
    chrono_compute_compiler
    PUBLIC
        slang::slang
    PRIVATE
        chrono_compute_miniz
        chrono_compute_warnings
)
set_target_properties(
    chrono_compute_compiler
    PROPERTIES
        POSITION_INDEPENDENT_CODE ON
)

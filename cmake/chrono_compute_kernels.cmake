# SPDX-License-Identifier: BSD-3-Clause
include_guard(GLOBAL)
set(chrono_compute_cpu_kernel_options
    -w
    -fno-strict-aliasing
    -fwrapv
    -ffp-contract=off
    -fno-math-errno
    -fno-trapping-math
)
function(chrono_compute_add_kernels target)
    cmake_parse_arguments(PARSE_ARGV 1 ARG "SKIP_DETERMINISTIC" "SOURCE;NAMESPACE" "")
    cmake_path(GET ARG_SOURCE STEM stem)
    cmake_path(ABSOLUTE_PATH ARG_SOURCE OUTPUT_VARIABLE source)
    set(header "${CMAKE_CURRENT_BINARY_DIR}/${stem}_kernels.h")
    set(cpu_source "${CMAKE_CURRENT_BINARY_DIR}/${stem}_kernels.cpp")
    set(include_directories "$<TARGET_PROPERTY:${target},INCLUDE_DIRECTORIES>")

    add_custom_command(
        OUTPUT
            "${header}"
            "${cpu_source}"
        COMMAND
            chrono_compute::kernel_compiler
            "--source=${source}"
            "--output=${header}"
            "--depfile=${header}.d"
            "--namespace=${ARG_NAMESPACE}"
            "--include=${CMAKE_CURRENT_SOURCE_DIR}"
            "$<LIST:TRANSFORM,${include_directories},PREPEND,--include=>"
            "$<$<CONFIG:Debug>:--define=CHRONO_COMPUTE_DEBUG>"
            "$<$<BOOL:${CHRONO_COMPUTE_METAL_KERNELS}>:--metal>"
            "$<$<BOOL:${ARG_SKIP_DETERMINISTIC}>:--skip-deterministic>"
        DEPENDS
            "${source}"
            chrono_compute::kernel_compiler
        DEPFILE "${header}.d"
        COMMENT "Compiling the kernels in ${ARG_SOURCE}"
        COMMAND_EXPAND_LISTS
        VERBATIM
    )
    add_custom_target(
        ${target}_${stem}_kernels
        DEPENDS
            "${header}"
            "${cpu_source}"
    )
    add_dependencies(
        ${target}
        ${target}_${stem}_kernels
    )
    target_sources(
        ${target}
        PRIVATE
            "${header}"
            "${cpu_source}"
    )
    set_source_files_properties(
        "${cpu_source}"
        TARGET_DIRECTORY ${target}
        PROPERTIES
            COMPILE_OPTIONS
                "$<IF:$<CXX_COMPILER_ID:MSVC>,/w,${chrono_compute_cpu_kernel_options}>"
            SKIP_LINTING ON
            SKIP_UNITY_BUILD_INCLUSION ON
    )
    target_include_directories(
        ${target}
        PRIVATE
            "${CMAKE_CURRENT_SOURCE_DIR}"
            "${CMAKE_CURRENT_BINARY_DIR}"
    )
endfunction()

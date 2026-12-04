# SPDX-License-Identifier: BSD-3-Clause
set(CHRONO_COMPUTE_KERNEL_TARGETS
    "spirv;cuda;metal;wgsl"
    CACHE STRING
    "Kernel targets to generate code for, out of spirv, cuda, metal and wgsl"
)

function(chrono_compute_target_kernels target)
    cmake_parse_arguments(PARSE_ARGV 1 ARG "" "NAMESPACE" "SOURCES;TARGETS;DETERMINISM;HEADERS")
    if(NOT TARGET ${target})
        message(
            FATAL_ERROR
            "chrono_compute_target_kernels(${target}) adds kernels to an existing target, so create ${target} first"
        )
    endif()
    if(NOT ARG_NAMESPACE OR NOT ARG_SOURCES)
        message(
            FATAL_ERROR
            "chrono_compute_target_kernels(${target}) needs a NAMESPACE and SOURCES"
        )
    endif()

    set(kinds)
    foreach(kind IN LISTS CHRONO_COMPUTE_KERNEL_TARGETS)
        if(NOT ARG_TARGETS OR kind IN_LIST ARG_TARGETS)
            list(APPEND kinds ${kind})
        endif()
    endforeach()
    set(warnings)
    if(CHRONO_COMPUTE_WARNINGS_AS_ERRORS)
        set(warnings --warnings-as-errors)
    endif()

    set(generated "${CMAKE_CURRENT_BINARY_DIR}/${target}_kernels")
    set(outputs)
    foreach(source IN LISTS ARG_SOURCES)
        get_filename_component(source "${source}" ABSOLUTE)
        get_filename_component(module "${source}" NAME_WE)
        set(prefix "${generated}/${target}/${module}")
        add_custom_command(
            OUTPUT
                "${prefix}.h"
                "${prefix}.cpp"
            COMMAND
                chrono_compute::kernel_compiler "${source}" --namespace ${ARG_NAMESPACE} --header
                "${prefix}.h" --output "${prefix}.cpp" --depfile "${prefix}.d" --targets "${kinds}"
                --determinism "${ARG_DETERMINISM}" --include-directories
                "$<TARGET_PROPERTY:${target},INCLUDE_DIRECTORIES>" --extra-headers "${ARG_HEADERS}"
                ${warnings}
            DEPENDS
                "${source}"
                chrono_compute::kernel_compiler
            DEPFILE "${prefix}.d"
            COMMENT "Compiling Slang kernels ${module}"
            VERBATIM
        )
        list(
            APPEND outputs
            "${prefix}.h"
            "${prefix}.cpp"
        )
    endforeach()

    target_sources(${target} PRIVATE ${outputs})
    target_include_directories(${target} PUBLIC "$<BUILD_INTERFACE:${generated}>")
    target_link_libraries(${target} PUBLIC chrono_compute::device)
endfunction()

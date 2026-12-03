# SPDX-License-Identifier: BSD-3-Clause
include(GenerateExportHeader)

set(CHRONO_COMPUTE_EXPORT_MSVC "#ifdef _MSC_VER\n#pragma warning(disable : 4251 4275)\n#endif")

function(chrono_compute_warnings target)
    if(MSVC)
        target_compile_options(${target} PRIVATE /W4)
    else()
        target_compile_options(
            ${target}
            PRIVATE
                -Wall
                -Wextra
                -Wpedantic
                -Wshadow
                -Wno-missing-field-initializers
        )
    endif()

    if(NOT CHRONO_COMPUTE_WARNINGS_AS_ERRORS)
        return()
    endif()
    if(MSVC)
        target_compile_options(${target} PRIVATE /WX)
        target_link_options(${target} PRIVATE /WX)
    elseif(APPLE)
        target_compile_options(${target} PRIVATE -Werror)
        target_link_options(${target} PRIVATE "LINKER:-fatal_warnings")
    else()
        target_compile_options(${target} PRIVATE -Werror)
        target_link_options(${target} PRIVATE "LINKER:--fatal-warnings")
    endif()
endfunction()

function(chrono_compute_coverage target)
    if(NOT CHRONO_COMPUTE_COVERAGE)
        return()
    endif()
    target_compile_options(
        ${target}
        PRIVATE
            --coverage
            -fprofile-update=atomic
            -Og
            -g
    )
    target_link_options(${target} PRIVATE --coverage)
endfunction()

function(chrono_compute_install_library name)
    cmake_parse_arguments(PARSE_ARGV 1 ARG "" "" "PUBLIC_HEADERS")
    set(target chrono_compute_${name})
    install(TARGETS ${target} EXPORT chrono_compute_targets)

    file(
        RELATIVE_PATH
        directory
        "${CHRONO_COMPUTE_SOURCE_INCLUDE_DIR}"
        "${CMAKE_CURRENT_SOURCE_DIR}"
    )
    foreach(header IN LISTS ARG_PUBLIC_HEADERS)
        get_filename_component(subdirectory "${directory}/${header}" DIRECTORY)
        install(FILES "${header}" DESTINATION "${CMAKE_INSTALL_INCLUDEDIR}/${subdirectory}")
    endforeach()

    get_target_property(type ${target} TYPE)
    if(type STREQUAL "SHARED_LIBRARY")
        install(
            FILES
                "${CHRONO_COMPUTE_GENERATED_INCLUDE_DIR}/chrono_compute/${name}_export.h"
            DESTINATION "${CMAKE_INSTALL_INCLUDEDIR}/chrono_compute"
        )
    endif()
endfunction()

function(chrono_compute_library name)
    cmake_parse_arguments(
        PARSE_ARGV 1
        ARG
        ""
        ""
        "SOURCES;PUBLIC_HEADERS;PUBLIC_DEPENDS;PRIVATE_DEPENDS"
    )
    set(target chrono_compute_${name})
    list(TRANSFORM ARG_PUBLIC_DEPENDS PREPEND "chrono_compute::")
    list(TRANSFORM ARG_PRIVATE_DEPENDS PREPEND "chrono_compute::")

    if(ARG_SOURCES)
        add_library(${target} SHARED ${ARG_SOURCES})
        target_include_directories(
            ${target}
            PUBLIC
                "$<BUILD_INTERFACE:${CHRONO_COMPUTE_SOURCE_INCLUDE_DIR}>"
                "$<BUILD_INTERFACE:${CHRONO_COMPUTE_GENERATED_INCLUDE_DIR}>"
                "$<INSTALL_INTERFACE:${CMAKE_INSTALL_INCLUDEDIR}>"
        )
        target_compile_features(${target} PUBLIC cxx_std_17)
        target_link_libraries(${target} PUBLIC ${ARG_PUBLIC_DEPENDS} PRIVATE ${ARG_PRIVATE_DEPENDS})
        set_target_properties(
            ${target}
            PROPERTIES
                VERSION
                    "${PROJECT_VERSION}"
                SOVERSION
                    "${PROJECT_VERSION_MAJOR}.${PROJECT_VERSION_MINOR}"
                INSTALL_RPATH
                    "$<IF:$<PLATFORM_ID:Darwin>,@loader_path,$ORIGIN>"
        )
        if(CMAKE_SYSTEM_NAME STREQUAL "Linux")
            target_link_options(
                ${target}
                PRIVATE
                    "LINKER:--exclude-libs,ALL"
                    "LINKER:-Bsymbolic-functions"
            )
        endif()

        string(TOUPPER "${name}" upper)
        generate_export_header(
            ${target}
            BASE_NAME CHRONO_COMPUTE_${upper}
            EXPORT_MACRO_NAME CHRONO_COMPUTE_${upper}_API
            EXPORT_FILE_NAME
                "${CHRONO_COMPUTE_GENERATED_INCLUDE_DIR}/chrono_compute/${name}_export.h"
            CUSTOM_CONTENT_FROM_VARIABLE CHRONO_COMPUTE_EXPORT_MSVC
        )
        chrono_compute_warnings(${target})
        chrono_compute_coverage(${target})
    elseif(ARG_PRIVATE_DEPENDS)
        message(
            FATAL_ERROR
            "header-only chrono_compute_library(${name}) can't have PRIVATE_DEPENDS"
        )
    else()
        add_library(${target} INTERFACE)
        target_include_directories(
            ${target}
            INTERFACE
                "$<BUILD_INTERFACE:${CHRONO_COMPUTE_SOURCE_INCLUDE_DIR}>"
                "$<INSTALL_INTERFACE:${CMAKE_INSTALL_INCLUDEDIR}>"
        )
        target_compile_features(${target} INTERFACE cxx_std_17)
        target_link_libraries(${target} INTERFACE ${ARG_PUBLIC_DEPENDS})
    endif()

    set_target_properties(
        ${target}
        PROPERTIES
            EXPORT_NAME
                ${name}
    )
    add_library(chrono_compute::${name} ALIAS ${target})
    set_property(
        GLOBAL
        APPEND
        PROPERTY
            CHRONO_COMPUTE_LIBRARIES
                ${name}
    )

    if(CHRONO_COMPUTE_INSTALL)
        chrono_compute_install_library(${name} PUBLIC_HEADERS ${ARG_PUBLIC_HEADERS})
    endif()
endfunction()

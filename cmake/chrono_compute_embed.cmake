# SPDX-License-Identifier: BSD-3-Clause
function(_chrono_compute_read_elements file prefix suffix output)
    file(READ "${file}" bytes HEX)
    string(REPEAT "[0-9a-f]" 64 line)
    string(
        REGEX REPLACE "(${line})"
        "\\1\n"
        bytes
        "${bytes}"
    )
    string(
        REGEX REPLACE "([0-9a-f][0-9a-f])"
        "${prefix}\\1${suffix},"
        bytes
        "${bytes}"
    )
    set(${output} "${bytes}" PARENT_SCOPE)
endfunction()

function(_chrono_compute_write_file)
    _chrono_compute_read_elements("${FILE}" "0x" "" bytes)
    file(
        WRITE "${OUTPUT}"
        "#include <cstddef>\n\n"
        "namespace ${NAMESPACE} {\n\n"
        "extern const unsigned char ${VARIABLE}[] = {\n${bytes}};\n"
        "extern const std::size_t ${VARIABLE}_size = sizeof(${VARIABLE});\n\n"
        "}  // namespace ${NAMESPACE}\n"
    )
endfunction()

function(_chrono_compute_write_header)
    string(REPLACE "|" ";" files "${FILES}")

    if(FORMAT STREQUAL "sources")
        set(includes "#include \"chrono_compute/runtime/core/File.h\"\n")
        set(element_type SourceFile)
        set(element_template "    {\"@file@\", @text@},\n")
    else()
        set(includes "#include <string_view>\n")
        set(element_type std::string_view)
        set(element_template "    @text@,\n")
    endif()

    set(arrays "")
    set(elements "")
    set(index 0)
    foreach(file IN LISTS files)
        _chrono_compute_read_elements("${BASE_DIR}/${file}" "'\\\\x" "'" bytes)
        set(name "${VARIABLE}_${index}")
        string(APPEND arrays "inline constexpr char ${name}[] = {\n${bytes}'\\0'};\n\n")
        set(text "std::string_view(${name}, sizeof(${name}) - 1)")
        string(CONFIGURE "${element_template}" element @ONLY)
        string(APPEND elements "${element}")
        math(EXPR index "${index} + 1")
    endforeach()

    file(
        WRITE "${OUTPUT}"
        "#pragma once\n\n"
        "${includes}\n"
        "namespace chrono_compute {\n\n"
        "${arrays}"
        "inline constexpr ${element_type} ${VARIABLE}[] = {\n${elements}};\n\n"
        "}  // namespace chrono_compute\n"
    )
endfunction()

if(CMAKE_SCRIPT_MODE_FILE STREQUAL CMAKE_CURRENT_LIST_FILE)
    if(FORMAT STREQUAL "file")
        _chrono_compute_write_file()
    else()
        _chrono_compute_write_header()
    endif()
    return()
endif()

include_guard(GLOBAL)

function(chrono_compute_embed_file target)
    cmake_parse_arguments(PARSE_ARGV 1 ARG "" "FILE;NAMESPACE;VARIABLE" "")
    cmake_path(ABSOLUTE_PATH ARG_FILE OUTPUT_VARIABLE file)
    set(output "${CMAKE_CURRENT_BINARY_DIR}/${ARG_VARIABLE}.cpp")

    add_custom_command(
        OUTPUT
            "${output}"
        COMMAND
            "${CMAKE_COMMAND}" "-DOUTPUT=${output}" -DFORMAT=file "-DVARIABLE=${ARG_VARIABLE}"
            "-DNAMESPACE=${ARG_NAMESPACE}" "-DFILE=${file}" -P "${CMAKE_CURRENT_FUNCTION_LIST_FILE}"
        DEPENDS
            "${file}"
            "${CMAKE_CURRENT_FUNCTION_LIST_FILE}"
        COMMENT "Embedding ${ARG_FILE}"
        VERBATIM
    )
    add_custom_target(${target}_${ARG_VARIABLE} DEPENDS "${output}")
    add_dependencies(
        ${target}
        ${target}_${ARG_VARIABLE}
    )
    target_sources(${target} PRIVATE "${output}")
endfunction()

function(_chrono_compute_embed_files target format)
    cmake_parse_arguments(PARSE_ARGV 2 ARG "" "HEADER;VARIABLE;BASE_DIR" "FILES")
    set(output "${CMAKE_CURRENT_BINARY_DIR}/${ARG_HEADER}")
    list(TRANSFORM ARG_FILES PREPEND "${ARG_BASE_DIR}/" OUTPUT_VARIABLE inputs)
    string(REPLACE ";" "|" files "${ARG_FILES}")

    add_custom_command(
        OUTPUT
            "${output}"
        COMMAND
            "${CMAKE_COMMAND}" "-DOUTPUT=${output}" "-DFORMAT=${format}"
            "-DVARIABLE=${ARG_VARIABLE}" "-DBASE_DIR=${ARG_BASE_DIR}" "-DFILES=${files}" -P
            "${CMAKE_CURRENT_FUNCTION_LIST_FILE}"
        DEPENDS
            ${inputs}
            "${CMAKE_CURRENT_FUNCTION_LIST_FILE}"
        COMMENT "Embedding ${ARG_HEADER}"
        VERBATIM
    )
    add_custom_target(${target}_${ARG_VARIABLE} DEPENDS "${output}")
    add_dependencies(
        ${target}
        ${target}_${ARG_VARIABLE}
    )
    target_include_directories(
        ${target}
        PRIVATE
            "${CMAKE_CURRENT_BINARY_DIR}"
    )
endfunction()

function(chrono_compute_embed_sources target)
    _chrono_compute_embed_files(${target} sources ${ARGN})
endfunction()

function(chrono_compute_embed_text target)
    _chrono_compute_embed_files(${target} text ${ARGN})
endfunction()

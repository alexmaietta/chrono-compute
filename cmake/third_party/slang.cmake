# SPDX-License-Identifier: BSD-3-Clause
set(chrono_compute_slang_version 2026.22.1)
set(chrono_compute_slang_releases
    "Linux|x86_64|linux-x86_64-glibc-2.27|f993992794078ad1386b3acd9bc755eb36407d0994b7e7aee21f8f94f89150a9"
    "Linux|aarch64|linux-aarch64-glibc-2.28|31f5d557c7ad6880d29b5fc0eac15e7b37ecfb748a1ea0fb27277ec9ddd36cea"
    "Darwin|aarch64|macos-aarch64|ca329cb05ff47c0216c5208481d3488c67f998c9b8d8b7780f6a15d82a0a356b"
    "Darwin|x86_64|macos-x86_64|8aed14d3feb644fe12cab00f85a00cf31477199d585a23c20f5f1e2efee43d66"
    "Windows|x86_64|windows-x86_64|e72344f7b0323cec8b039c534caaf4680e7ba629489fc796ea4c7f7adb7deb68"
    "Windows|aarch64|windows-aarch64|7c50b36af8428533f524604d10cf84936dbd94d8536940d0611cb754ad4bea7c"
)

set(chrono_compute_slang_processor "${CMAKE_SYSTEM_PROCESSOR}")
if(chrono_compute_slang_processor MATCHES "^(AMD64|amd64)$")
    set(chrono_compute_slang_processor x86_64)
elseif(chrono_compute_slang_processor MATCHES "^(arm64|ARM64)$")
    set(chrono_compute_slang_processor aarch64)
endif()

set(chrono_compute_slang_platform "")
foreach(chrono_compute_slang_release IN LISTS chrono_compute_slang_releases)
    string(
        REPLACE "|"
        ";"
        chrono_compute_slang_release
        "${chrono_compute_slang_release}"
    )
    list(GET chrono_compute_slang_release 0 chrono_compute_slang_system)
    list(GET chrono_compute_slang_release 1 chrono_compute_slang_release_processor)
    if(
        chrono_compute_slang_system
            STREQUAL
            CMAKE_SYSTEM_NAME
        AND chrono_compute_slang_release_processor
            STREQUAL
            chrono_compute_slang_processor
    )
        list(GET chrono_compute_slang_release 2 chrono_compute_slang_platform)
        list(GET chrono_compute_slang_release 3 chrono_compute_slang_hash)
    endif()
endforeach()
if(chrono_compute_slang_platform STREQUAL "")
    message(
        FATAL_ERROR
        "Slang ${chrono_compute_slang_version} has no prebuilt release for ${CMAKE_SYSTEM_NAME} ${CMAKE_SYSTEM_PROCESSOR}"
    )
endif()

FetchContent_Declare(
    slang
    URL
        "https://github.com/shader-slang/slang/releases/download/v${chrono_compute_slang_version}/slang-${chrono_compute_slang_version}-${chrono_compute_slang_platform}.zip"
    URL_HASH SHA256=${chrono_compute_slang_hash}
)
FetchContent_MakeAvailable(slang)
find_package(
    slang
    ${chrono_compute_slang_version}
    EXACT
    CONFIG
    REQUIRED
    PATHS
        "${slang_SOURCE_DIR}/lib/cmake/slang"
        "${slang_SOURCE_DIR}/lib64/cmake/slang"
        "${slang_SOURCE_DIR}/cmake"
    NO_DEFAULT_PATH
    NO_CMAKE_FIND_ROOT_PATH
)

if(WIN32)
    set(CHRONO_COMPUTE_SLANG_RUNTIME_DIR "${slang_SOURCE_DIR}/bin")
    set(CHRONO_COMPUTE_SLANG_INSTALL_DIR "${CMAKE_INSTALL_BINDIR}")
else()
    set(CHRONO_COMPUTE_SLANG_RUNTIME_DIR "${slang_SOURCE_DIR}/lib")
    set(CHRONO_COMPUTE_SLANG_INSTALL_DIR "${CMAKE_INSTALL_LIBDIR}")
endif()
file(
    GLOB chrono_compute_slang_files
    "${CHRONO_COMPUTE_SLANG_RUNTIME_DIR}/*slang-compiler*"
    "${CHRONO_COMPUTE_SLANG_RUNTIME_DIR}/*slang-glslang*"
    "${CHRONO_COMPUTE_SLANG_RUNTIME_DIR}/*slang-glsl-module*"
    "${CHRONO_COMPUTE_SLANG_RUNTIME_DIR}/slang.dll"
)
set(CHRONO_COMPUTE_SLANG_RUNTIME)
foreach(chrono_compute_slang_file IN LISTS chrono_compute_slang_files)
    if(NOT IS_SYMLINK "${chrono_compute_slang_file}")
        list(APPEND CHRONO_COMPUTE_SLANG_RUNTIME "${chrono_compute_slang_file}")
    endif()
endforeach()

function(chrono_compute_copy_slang_runtime target)
    if(WIN32)
        add_custom_command(
            TARGET ${target}
            POST_BUILD
            COMMAND
                "${CMAKE_COMMAND}" -E copy_if_different $<TARGET_RUNTIME_DLLS:${target}>
                ${CHRONO_COMPUTE_SLANG_RUNTIME} "$<TARGET_FILE_DIR:${target}>"
            COMMAND_EXPAND_LISTS
        )
    endif()
endfunction()

if(CHRONO_COMPUTE_INSTALL)
    install(FILES ${CHRONO_COMPUTE_SLANG_RUNTIME} DESTINATION "${CHRONO_COMPUTE_SLANG_INSTALL_DIR}")
endif()

set(chrono_compute_slang_prelude_headers
    slang-cpp-prelude.h
    slang-cpp-scalar-intrinsics.h
    slang-cpp-types-core.h
    slang-cpp-types.h
    slang-llvm.h
)
add_library(chrono_compute_slang_prelude INTERFACE)
target_include_directories(
    chrono_compute_slang_prelude
    SYSTEM
    INTERFACE
        "$<BUILD_INTERFACE:${slang_SOURCE_DIR}/include>"
        "$<INSTALL_INTERFACE:${CMAKE_INSTALL_INCLUDEDIR}/chrono_compute/slang>"
)
set_target_properties(
    chrono_compute_slang_prelude
    PROPERTIES
        EXPORT_NAME
            slang_prelude
)
add_library(chrono_compute::slang_prelude ALIAS chrono_compute_slang_prelude)

if(CHRONO_COMPUTE_INSTALL)
    list(TRANSFORM chrono_compute_slang_prelude_headers PREPEND "${slang_SOURCE_DIR}/include/")
    install(TARGETS chrono_compute_slang_prelude EXPORT chrono_compute_targets)
    install(
        FILES
            ${chrono_compute_slang_prelude_headers}
        DESTINATION "${CMAKE_INSTALL_INCLUDEDIR}/chrono_compute/slang"
    )
endif()

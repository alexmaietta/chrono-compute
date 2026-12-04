# SPDX-License-Identifier: BSD-3-Clause
include(CMakePackageConfigHelpers)

set(chrono_compute_directory "${PROJECT_SOURCE_DIR}")
while(chrono_compute_directory)
    get_directory_property(
        chrono_compute_excluded
        DIRECTORY "${chrono_compute_directory}"
        EXCLUDE_FROM_ALL
    )
    if(chrono_compute_excluded)
        message(
            FATAL_ERROR
            "CHRONO_COMPUTE_INSTALL is on, but ${chrono_compute_directory} is added with EXCLUDE_FROM_ALL, "
            "so CMake drops chrono_compute's install rules and the installed package can't be found. "
            "Fetch chrono_compute without EXCLUDE_FROM_ALL when the parent project installs, "
            "or turn CHRONO_COMPUTE_INSTALL off when it doesn't."
        )
    endif()
    get_directory_property(
        chrono_compute_directory
        DIRECTORY "${chrono_compute_directory}"
        PARENT_DIRECTORY
    )
endwhile()

set(CHRONO_COMPUTE_INSTALL_CMAKEDIR "${CMAKE_INSTALL_LIBDIR}/cmake/chrono_compute")
get_property(CHRONO_COMPUTE_INSTALL_COMPONENTS GLOBAL PROPERTY CHRONO_COMPUTE_LIBRARIES)

install(
    EXPORT chrono_compute_targets
    NAMESPACE chrono_compute::
    FILE chrono_computeTargets.cmake
    DESTINATION "${CHRONO_COMPUTE_INSTALL_CMAKEDIR}"
)
configure_package_config_file(
    "${PROJECT_SOURCE_DIR}/cmake/chrono_computeConfig.cmake.in"
    "${PROJECT_BINARY_DIR}/chrono_computeConfig.cmake"
    INSTALL_DESTINATION "${CHRONO_COMPUTE_INSTALL_CMAKEDIR}"
)
write_basic_package_version_file(
    "${PROJECT_BINARY_DIR}/chrono_computeConfigVersion.cmake"
    VERSION "${PROJECT_VERSION}"
    COMPATIBILITY SameMinorVersion
)
install(
    FILES
        "${PROJECT_BINARY_DIR}/chrono_computeConfig.cmake"
        "${PROJECT_BINARY_DIR}/chrono_computeConfigVersion.cmake"
        "${PROJECT_SOURCE_DIR}/cmake/chrono_computeKernels.cmake"
        "${PROJECT_SOURCE_DIR}/cmake/chrono_computePython.cmake"
    DESTINATION "${CHRONO_COMPUTE_INSTALL_CMAKEDIR}"
)

set(CHRONO_COMPUTE_PC_LIBS "")
foreach(chrono_compute_library IN LISTS CHRONO_COMPUTE_INSTALL_COMPONENTS)
    get_target_property(chrono_compute_type chrono_compute_${chrono_compute_library} TYPE)
    if(chrono_compute_type STREQUAL "SHARED_LIBRARY")
        list(PREPEND CHRONO_COMPUTE_PC_LIBS "-lchrono_compute_${chrono_compute_library}")
    endif()
endforeach()
list(JOIN CHRONO_COMPUTE_PC_LIBS " " CHRONO_COMPUTE_PC_LIBS)

cmake_path(
    RELATIVE_PATH PROJECT_BINARY_DIR
    BASE_DIRECTORY "${PROJECT_BINARY_DIR}/${CMAKE_INSTALL_LIBDIR}/pkgconfig"
    OUTPUT_VARIABLE CHRONO_COMPUTE_PC_PREFIX
)
foreach(chrono_compute_kind IN ITEMS LIBDIR INCLUDEDIR)
    if(IS_ABSOLUTE "${CMAKE_INSTALL_${chrono_compute_kind}}")
        set(CHRONO_COMPUTE_PC_${chrono_compute_kind} "${CMAKE_INSTALL_${chrono_compute_kind}}")
    else()
        set(CHRONO_COMPUTE_PC_${chrono_compute_kind}
            "\${prefix}/${CMAKE_INSTALL_${chrono_compute_kind}}"
        )
    endif()
endforeach()
configure_file(
    "${PROJECT_SOURCE_DIR}/cmake/chrono_compute.pc.in"
    "${PROJECT_BINARY_DIR}/chrono_compute.pc"
    @ONLY
)
install(
    FILES
        "${PROJECT_BINARY_DIR}/chrono_compute.pc"
    DESTINATION "${CMAKE_INSTALL_LIBDIR}/pkgconfig"
)

install(
    FILES
        "${PROJECT_SOURCE_DIR}/LICENSE"
        "${PROJECT_SOURCE_DIR}/README.md"
        "${PROJECT_SOURCE_DIR}/CHANGELOG.md"
    DESTINATION "${CMAKE_INSTALL_DOCDIR}"
)

if(SKBUILD)
    install(
        FILES
            "${PROJECT_SOURCE_DIR}/src/chrono_compute/python/chrono_compute_libs/__init__.py"
            "${PROJECT_SOURCE_DIR}/src/chrono_compute/python/chrono_compute_libs/py.typed"
        DESTINATION .
    )
endif()

set(CPACK_PACKAGE_NAME chrono-compute)
set(CPACK_PACKAGE_VERSION "${CHRONO_COMPUTE_VERSION}")
set(CPACK_PACKAGE_VENDOR "Simulation-Based Engineering Laboratory, University of Wisconsin-Madison")
set(CPACK_PACKAGE_DESCRIPTION_SUMMARY "${PROJECT_DESCRIPTION}")
set(CPACK_PACKAGE_HOMEPAGE_URL "${PROJECT_HOMEPAGE_URL}")
set(CPACK_RESOURCE_FILE_LICENSE "${PROJECT_SOURCE_DIR}/LICENSE")
set(CPACK_PACKAGE_DIRECTORY "${PROJECT_BINARY_DIR}/packages")

set(chrono_compute_package_arch "${CMAKE_SYSTEM_PROCESSOR}")
if(CMAKE_SYSTEM_PROCESSOR MATCHES "^(x86_64|AMD64)$")
    set(chrono_compute_package_arch x86_64)
elseif(CMAKE_SYSTEM_PROCESSOR MATCHES "^(aarch64|arm64|ARM64)$")
    set(chrono_compute_package_arch aarch64)
endif()
set(chrono_compute_package_system "${CMAKE_SYSTEM_NAME}")
if(APPLE)
    set(chrono_compute_package_system macOS)
endif()
set(CPACK_SYSTEM_NAME "${chrono_compute_package_system}-${chrono_compute_package_arch}")

if(WIN32)
    set(CPACK_GENERATOR ZIP)
else()
    set(CPACK_GENERATOR TGZ)
endif()
set(CPACK_SOURCE_GENERATOR "")
include(CPack)

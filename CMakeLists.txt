cmake_minimum_required(VERSION 3.20)
project(strata_hrx_loom VERSION 0.1.0 LANGUAGES C CXX)

set(CMAKE_C_STANDARD 17)
set(CMAKE_C_STANDARD_REQUIRED ON)
set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

# Resolve external HRX-Loom dependencies from CMake cache or environment variables
# (no machine-specific hardcoded paths required).
set(_env_hrx_sys "$ENV{HRX_SYSTEM_DIR}")
set(_env_loom_bin "$ENV{HRX_LOOM_BIN_DIR}")

if(NOT DEFINED HRX_LOOMC_INCLUDE_DIR AND _env_hrx_sys)
    set(HRX_LOOMC_INCLUDE_DIR "${_env_hrx_sys}/loom/binding/c/include")
endif()
if(NOT DEFINED HRX_IREE_INCLUDE_DIR AND _env_hrx_sys)
    set(HRX_IREE_INCLUDE_DIR "${_env_hrx_sys}/runtime/src")
endif()
if(NOT DEFINED HRX_LOOMC_DLL AND _env_loom_bin)
    if(WIN32)
        set(HRX_LOOMC_DLL "${_env_loom_bin}/loomc.dll")
    else()
        set(HRX_LOOMC_DLL "${_env_loom_bin}/libloomc.so")
    endif()
endif()
if(NOT DEFINED HRX_IREE_DLL AND _env_loom_bin)
    if(WIN32)
        set(HRX_IREE_DLL "${_env_loom_bin}/iree.dll")
    else()
        set(HRX_IREE_DLL "${_env_loom_bin}/libiree.so")
    endif()
endif()

set(HRX_LOOMC_INCLUDE_DIR "" CACHE PATH "Path to ROCm/hrx-system/loom/binding/c/include")
set(HRX_IREE_INCLUDE_DIR "" CACHE PATH "Path to ROCm/hrx-system/runtime/src")
set(HRX_LOOMC_DLL "" CACHE FILEPATH "Path to loomc shared library (loomc.dll / libloomc.so)")
set(HRX_IREE_DLL "" CACHE FILEPATH "Path to iree shared library (iree.dll / libiree.so)")

foreach(_var HRX_LOOMC_INCLUDE_DIR HRX_IREE_INCLUDE_DIR HRX_LOOMC_DLL HRX_IREE_DLL)
    if(NOT ${_var})
        message(FATAL_ERROR
            "${_var} is not set. Provide -D${_var}=... or set environment variables "
            "HRX_SYSTEM_DIR and HRX_LOOM_BIN_DIR.")
    endif()
endforeach()

function(configure_hrx_target target_name)
    target_include_directories(${target_name} PRIVATE
        "${CMAKE_CURRENT_SOURCE_DIR}"
        "${HRX_LOOMC_INCLUDE_DIR}"
        "${HRX_IREE_INCLUDE_DIR}"
    )
    target_compile_definitions(${target_name} PRIVATE
        LOOMC_USING_SHARED_LIBRARY=1
        IREE_ALLOCATOR_SYSTEM_CTL=iree_allocator_libc_ctl
        _FILE_OFFSET_BITS=64
        STRATA_HRX_VERSION="${PROJECT_VERSION}"
    )
    if(MSVC)
        target_compile_options(${target_name} PRIVATE /W3 /O2 /utf-8)
    else()
        target_compile_options(${target_name} PRIVATE -Wall -Wextra -O2)
    endif()
    if(WIN32)
        target_link_libraries(${target_name} PRIVATE "${HRX_LOOMC_DLL}" "${HRX_IREE_DLL}" shell32)
    else()
        target_link_libraries(${target_name} PRIVATE "${HRX_LOOMC_DLL}" "${HRX_IREE_DLL}")
    endif()
endfunction()

option(STRATA_HRX_BUILD_LEGACY_E2E "Build legacy T=1-only strata_hrx_e2e target" OFF)
if(STRATA_HRX_BUILD_LEGACY_E2E AND EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/strata_hrx_e2e.cpp")
    add_executable(strata_hrx_e2e
        strata_hrx_e2e.cpp
        hrx_hal_runtime.c
    )
    configure_hrx_target(strata_hrx_e2e)
endif()

add_executable(strata_hrx_mtp
    strata_hrx_mtp.cpp
    hrx_hal_runtime.c
)
configure_hrx_target(strata_hrx_mtp)

include(GNUInstallDirs)
install(TARGETS strata_hrx_mtp RUNTIME DESTINATION ${CMAKE_INSTALL_BINDIR})
install(DIRECTORY "${CMAKE_CURRENT_SOURCE_DIR}/kernels" DESTINATION ${CMAKE_INSTALL_BINDIR})
install(FILES "${CMAKE_CURRENT_SOURCE_DIR}/server.py" "${CMAKE_CURRENT_SOURCE_DIR}/verify_gate.py"
        DESTINATION ${CMAKE_INSTALL_BINDIR})

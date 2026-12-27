cmake_minimum_required(VERSION 3.20)
project(strata_hrx_loom VERSION 0.3.1 LANGUAGES C CXX)

set(CMAKE_C_STANDARD 17)
set(CMAKE_C_STANDARD_REQUIRED ON)
set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

# Resolve external HRX-Loom dependencies from CMake cache or environment variables
# (no machine-specific hardcoded paths required).
set(_env_hrx_sys "$ENV{HRX_SYSTEM_DIR}")
set(_env_loom_bin "$ENV{HRX_LOOM_BIN_DIR}")

set(HRX_LOOMC_INCLUDE_DIR "" CACHE PATH "Path to ROCm/hrx-system/loom/binding/c/include")
set(HRX_IREE_INCLUDE_DIR "" CACHE PATH "Path to ROCm/hrx-system/runtime/src")
set(HRX_LOOMC_DLL "" CACHE FILEPATH "Path to loomc shared library (loomc.dll / libloomc.so)")
set(HRX_IREE_DLL "" CACHE FILEPATH "Path to iree shared library (iree.dll / libiree.so)")

if(NOT HRX_LOOMC_INCLUDE_DIR AND _env_hrx_sys)
    set(HRX_LOOMC_INCLUDE_DIR "${_env_hrx_sys}/loom/binding/c/include" CACHE PATH "Path to ROCm/hrx-system/loom/binding/c/include" FORCE)
endif()
if(NOT HRX_IREE_INCLUDE_DIR AND _env_hrx_sys)
    set(HRX_IREE_INCLUDE_DIR "${_env_hrx_sys}/runtime/src" CACHE PATH "Path to ROCm/hrx-system/runtime/src" FORCE)
endif()
if(NOT HRX_LOOMC_DLL AND _env_loom_bin)
    if(WIN32)
        set(HRX_LOOMC_DLL "${_env_loom_bin}/loomc.dll" CACHE FILEPATH "Path to loomc shared library (loomc.dll / libloomc.so)" FORCE)
    else()
        set(HRX_LOOMC_DLL "${_env_loom_bin}/libloomc.so" CACHE FILEPATH "Path to loomc shared library (loomc.dll / libloomc.so)" FORCE)
    endif()
endif()
if(NOT HRX_IREE_DLL AND _env_loom_bin)
    if(WIN32)
        set(HRX_IREE_DLL "${_env_loom_bin}/iree.dll" CACHE FILEPATH "Path to iree shared library (iree.dll / libiree.so)" FORCE)
    else()
        set(HRX_IREE_DLL "${_env_loom_bin}/libiree.so" CACHE FILEPATH "Path to iree shared library (iree.dll / libiree.so)" FORCE)
    endif()
endif()

foreach(_var HRX_LOOMC_INCLUDE_DIR HRX_IREE_INCLUDE_DIR HRX_LOOMC_DLL HRX_IREE_DLL)
    if(NOT ${_var})
        message(FATAL_ERROR
            "${_var} is not set. Provide -D${_var}=... or set environment variables "
            "HRX_SYSTEM_DIR and HRX_LOOM_BIN_DIR.")
    endif()
endforeach()

set(STRATA_HRX_HAS_RETAIN_PROFILE_METADATA 0)
if(EXISTS "${HRX_IREE_INCLUDE_DIR}/iree/hal/command_buffer.h")
    file(READ "${HRX_IREE_INCLUDE_DIR}/iree/hal/command_buffer.h" _iree_cb_hdr)
    if(_iree_cb_hdr MATCHES "IREE_HAL_COMMAND_BUFFER_MODE_RETAIN_PROFILE_METADATA")
        set(STRATA_HRX_HAS_RETAIN_PROFILE_METADATA 1)
    endif()
endif()

option(STRATA_HRX_PORTABLE_RPATH "Embed only \$ORIGIN in RPATH/RUNPATH and strip build-machine paths for portable release builds" OFF)

function(configure_hrx_target target_name)
    target_include_directories(${target_name} PRIVATE
        "${CMAKE_CURRENT_SOURCE_DIR}"
        "${HRX_LOOMC_INCLUDE_DIR}"
        "${HRX_IREE_INCLUDE_DIR}"
    )
    if(STRATA_HRX_PORTABLE_RPATH)
        get_filename_component(_hrx_loomc_fp "${HRX_LOOMC_DLL}" NAME)
        get_filename_component(_hrx_iree_fp "${HRX_IREE_DLL}" NAME)
    else()
        set(_hrx_loomc_fp "${HRX_LOOMC_DLL}")
        set(_hrx_iree_fp "${HRX_IREE_DLL}")
    endif()
    target_compile_definitions(${target_name} PRIVATE
        LOOMC_USING_SHARED_LIBRARY=1
        IREE_ALLOCATOR_SYSTEM_CTL=iree_allocator_libc_ctl
        _FILE_OFFSET_BITS=64
        STRATA_HRX_VERSION="${PROJECT_VERSION}"
        STRATA_HRX_LOOMC_PATH="${_hrx_loomc_fp}"
        STRATA_HRX_IREE_PATH="${_hrx_iree_fp}"
        STRATA_HRX_HAS_RETAIN_PROFILE_METADATA=${STRATA_HRX_HAS_RETAIN_PROFILE_METADATA}
    )
    if(MSVC)
        target_compile_options(${target_name} PRIVATE /W3 /O2 /utf-8)
    else()
        target_compile_options(${target_name} PRIVATE -Wall -Wextra -O3)
        if(STRATA_HRX_PORTABLE_RPATH)
            target_compile_options(${target_name} PRIVATE "-ffile-prefix-map=${CMAKE_SOURCE_DIR}=.")
            if(_env_hrx_sys)
                target_compile_options(${target_name} PRIVATE "-ffile-prefix-map=${_env_hrx_sys}=hrx-system")
            endif()
        endif()
    endif()
    if(WIN32)
        target_link_libraries(${target_name} PRIVATE "${HRX_LOOMC_DLL}" "${HRX_IREE_DLL}" shell32 dxgi dxguid pdh)
    else()
        find_package(Threads REQUIRED)
        target_link_libraries(${target_name} PRIVATE "${HRX_LOOMC_DLL}" "${HRX_IREE_DLL}" Threads::Threads)
        if(STRATA_HRX_PORTABLE_RPATH)
            set_target_properties(${target_name} PROPERTIES
                BUILD_RPATH "$ORIGIN"
                INSTALL_RPATH "$ORIGIN"
                BUILD_WITH_INSTALL_RPATH ON
            )
        else()
            get_filename_component(_hrx_loomc_dir "${HRX_LOOMC_DLL}" DIRECTORY)
            get_filename_component(_hrx_iree_dir "${HRX_IREE_DLL}" DIRECTORY)
            set(_strata_rpaths "$ORIGIN" "${_hrx_loomc_dir}" "${_hrx_iree_dir}")
            list(REMOVE_DUPLICATES _strata_rpaths)
            set_target_properties(${target_name} PROPERTIES
                BUILD_RPATH "${_strata_rpaths}"
                INSTALL_RPATH "$ORIGIN"
            )
        endif()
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
              "${CMAKE_CURRENT_SOURCE_DIR}/LICENSE" "${CMAKE_CURRENT_SOURCE_DIR}/THIRD_PARTY_NOTICES.md"
        DESTINATION ${CMAKE_INSTALL_BINDIR})
install(FILES "${CMAKE_CURRENT_SOURCE_DIR}/tools/strata_vlm_server.py"
        DESTINATION "${CMAKE_INSTALL_BINDIR}/tools")

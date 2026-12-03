cmake_minimum_required(VERSION 3.23)

project(CyNRC
    VERSION 0.1.0
    DESCRIPTION "Cy Neural Radiance Cache - Real-time multi-bounce dynamic GI library built on CyNNL (C++20 + Slang + Vulkan 1.3)"
    LANGUAGES C CXX
)

# ---------------------------------------------------------------------------
# Options
# ---------------------------------------------------------------------------
option(CYNRC_ENABLE_VULKAN    "Build Vulkan 1.3 + Slang runtime (cynrc_vk)" ON)
option(CYNRC_BUILD_TESTS      "Build unit, parity, and Cornell Box tests"   ON)
option(CYNRC_BUILD_BENCHMARKS "Build Vulkan benchmarks (requires Vulkan)"   ON)
option(CYNRC_ENABLE_SANITIZERS "Instrument everything (CyNRC, CyNNL, tests) with AddressSanitizer (+ UBSan on GCC/Clang)" OFF)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)
set(CMAKE_EXPORT_COMPILE_COMMANDS ON)

# Sanitizers are global so that CyNNL (built in the same tree) is instrumented too: MSVC's ASan
# rejects linking instrumented and non-instrumented STL containers.
if(CYNRC_ENABLE_SANITIZERS)
    if(MSVC)
        foreach(_cfg_var CMAKE_C_FLAGS_DEBUG CMAKE_CXX_FLAGS_DEBUG)
            string(REGEX REPLACE "/RTC[1csu]*" "" ${_cfg_var} "${${_cfg_var}}") # /RTC is incompatible with ASan
        endforeach()
        add_compile_options(/fsanitize=address /Zi)
        add_link_options(/INCREMENTAL:NO /DEBUG)
    else()
        add_compile_options(-fsanitize=address,undefined -fno-sanitize-recover=undefined -fno-omit-frame-pointer)
        add_link_options(-fsanitize=address,undefined)
    endif()
    message(STATUS "CyNRC: sanitizers enabled")
endif()

# CyNRC modules are included by path, never through CMAKE_MODULE_PATH: CyNNL 0.3 (a subproject in
# add_subdirectory mode) resolves its own include(FetchDeps) / include(SlangCompile) through the
# inherited CMAKE_MODULE_PATH, so a cmake/FetchDeps.cmake of ours on that path would shadow CyNNL's.
include("${CMAKE_CURRENT_SOURCE_DIR}/cmake/ImportCyNNL.cmake")
include("${CMAKE_CURRENT_SOURCE_DIR}/cmake/FetchDeps.cmake")

# ---------------------------------------------------------------------------
# Warning / optimization flags helper
# ---------------------------------------------------------------------------
function(cynrc_configure_target target_name)
    if(MSVC)
        target_compile_options(${target_name} PRIVATE /W4 /permissive- /Zc:__cplusplus /MP)
        target_compile_definitions(${target_name} PRIVATE NOMINMAX _CRT_SECURE_NO_WARNINGS)
    else()
        target_compile_options(${target_name} PRIVATE -Wall -Wextra -Wpedantic)
    endif()
endfunction()

# ---------------------------------------------------------------------------
# Target: cynrc_core (100% C++20, zero Vulkan dependency)
# ---------------------------------------------------------------------------
add_library(cynrc_core STATIC
    src/core/config.cpp
    src/core/math.cpp
    src/core/cpu_session.cpp
    src/core/cornell_scene.cpp
)
add_library(cynrc::core ALIAS cynrc_core)

target_include_directories(cynrc_core
    PUBLIC
        $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>
        $<INSTALL_INTERFACE:include>
)

target_link_libraries(cynrc_core
    PUBLIC
        cynnl::core
)
cynrc_configure_target(cynrc_core)

# ---------------------------------------------------------------------------
# Target: cynrc_vk (Phase 2 & 3 - optional when CYNRC_ENABLE_VULKAN=ON)
# ---------------------------------------------------------------------------
if(CYNRC_ENABLE_VULKAN AND EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/src/vk/CMakeLists.txt")
    add_subdirectory(src/vk)
endif()

# ---------------------------------------------------------------------------
# Tests
# ---------------------------------------------------------------------------
# The Vulkan tests and benchmarks create their device with cynnl::vk_headless, which CyNNL only
# provides when it is built as a subproject (it is not part of the installed package).
set(CYNRC_HAS_VK_HEADLESS FALSE)
if(TARGET cynnl::vk_headless)
    set(CYNRC_HAS_VK_HEADLESS TRUE)
elseif(CYNRC_ENABLE_VULKAN AND (CYNRC_BUILD_TESTS OR CYNRC_BUILD_BENCHMARKS))
    message(STATUS "CyNRC: cynnl::vk_headless unavailable (installed CyNNL package): Vulkan tests and benchmarks are skipped")
endif()

if(CYNRC_BUILD_TESTS)
    enable_testing()

    add_executable(cynrc-tests-cpu
        tests/cpu/main.cpp
        tests/cpu/test_space_spread_demod.cpp
        tests/cpu/test_self_training_bootstrap.cpp
        tests/cpu/test_cornell_cpu.cpp
    )
    target_link_libraries(cynrc-tests-cpu PRIVATE cynrc::core doctest::doctest)
    cynrc_configure_target(cynrc-tests-cpu)
    add_test(NAME cynrc-tests-cpu COMMAND cynrc-tests-cpu)

    if(CYNRC_ENABLE_VULKAN AND TARGET cynrc::vk AND CYNRC_HAS_VK_HEADLESS AND EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/tests/vulkan/CMakeLists.txt")
        add_subdirectory(tests/vulkan)
    endif()
endif()

# ---------------------------------------------------------------------------
# Benchmarks (Phase 3)
# ---------------------------------------------------------------------------
if(CYNRC_BUILD_BENCHMARKS AND CYNRC_ENABLE_VULKAN AND TARGET cynrc::vk AND CYNRC_HAS_VK_HEADLESS AND EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/bench/CMakeLists.txt")
    add_subdirectory(bench)
endif()

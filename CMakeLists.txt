cmake_minimum_required(VERSION 3.22)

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

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)
set(CMAKE_EXPORT_COMPILE_COMMANDS ON)

list(APPEND CMAKE_MODULE_PATH "${CMAKE_CURRENT_SOURCE_DIR}/cmake")
include(ImportCyNNL)
include(FetchDeps)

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

    if(CYNRC_ENABLE_VULKAN AND TARGET cynrc::vk AND EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/tests/vulkan/CMakeLists.txt")
        add_subdirectory(tests/vulkan)
    endif()
endif()

# ---------------------------------------------------------------------------
# Benchmarks (Phase 3)
# ---------------------------------------------------------------------------
if(CYNRC_BUILD_BENCHMARKS AND CYNRC_ENABLE_VULKAN AND TARGET cynrc::vk AND EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/bench/CMakeLists.txt")
    add_subdirectory(bench)
endif()

---
id: quickstart
title: Build and run
description: Compile the CPU or Vulkan library and render the bundled Cornell Box.
section: Guide
parent: overview
order: 1
revision: 3
---

## Requirements {#requirements}

Use a C++20 compiler, CMake 3.23+ and Ninja. Keep a CyNNL checkout next to CyNRC, or supply its location with `CYNNL_DIR`. Tests fetch doctest 2.4.11 during configuration. The first dependency download needs network access.

The optional GPU build needs Vulkan 1.3 and a compatible driver. Its CMake scripts locate Slang or download the official compiler (default 2026.23). Slang comes from CyNNL’s CMake scripts; set `CYNNL_SLANGC_PATH` to use another `slangc` of the pinned version. On Windows, run from a Visual Studio developer shell with MSVC, CMake and Ninja available.

## Get the sources {#source}

```sh
git clone https://github.com/MrMybal/CyNNL.git
git clone https://github.com/MrMybal/CyNRC.git
cd CyNRC
```

## CPU build {#cpu}

```sh
cmake --preset cpu-release -DCYNNL_DIR=../CyNNL
cmake --build --preset cpu-release
ctest --preset cpu-release --output-on-failure
```

This produces `cynrc_core` and the CPU test executable without Vulkan or Slang. Use `cpu-debug` for the Debug configuration and `cpu-asan` for a Debug build instrumented with AddressSanitizer (plus UndefinedBehaviorSanitizer on GCC/Clang); `-DCYNRC_ENABLE_SANITIZERS=ON` does the same for any preset. On Windows, run the ASan executables from a Visual Studio developer shell so that the ASan runtime DLL is found. Disable tests with `-DCYNRC_BUILD_TESTS=OFF` when they are not needed.

## Vulkan build {#vulkan}

```sh
cmake --preset vk-release -DCYNNL_DIR=../CyNNL
cmake --build --preset vk-release
ctest --preset vk-release --output-on-failure
```

This also builds `cynrc_vk`, GPU tests and `cynrc-bench`. CyNNL 0.4 is built as a subproject in the same build tree. To use an installed CyNNL package instead, add `-DCYNRC_USE_INSTALLED_CYNNL=ON` at configuration time.

## Render the example {#render}

Run the executable from the repository root:

```sh
./build/vk-release/bench/cynrc-bench --skip-bench --dump-images build/cornell --cornell-res 512
```

On Windows, the executable is `build/vk-release/bench/cynrc-bench.exe`. The output directory contains `gt.ppm`, `1bounce.ppm`, `nrc_frame30.ppm`, `nrc_dynamic_frame40.ppm`, `raster_gi.ppm`, `raster_gi_quarter.ppm` and `raster_gi_indirect_only.ppm`. Open them with a PPM image viewer. Omit `--skip-bench` to also run GPU timing measurements; use `--only-bench` for timing alone.

Set `CYNRC_VK_DEVICE` to a device-name substring such as `NVIDIA` or `AMD` to choose a GPU for the example and GPU tests. [Troubleshooting](doc:troubleshooting) covers missing tools and unsupported devices.

## Link your application {#link}

Set the options before adding CyNRC to your CMake project. This CPU example assumes sibling directories:

```cmake
set(CYNNL_DIR "${CMAKE_CURRENT_SOURCE_DIR}/../CyNNL" CACHE PATH "CyNNL sources")
set(CYNRC_ENABLE_VULKAN OFF CACHE BOOL "" FORCE)
set(CYNRC_BUILD_TESTS OFF CACHE BOOL "" FORCE)
set(CYNRC_BUILD_BENCHMARKS OFF CACHE BOOL "" FORCE)
add_subdirectory("../CyNRC" "cynrc-build")
target_link_libraries(my_renderer PRIVATE cynrc::core)
```

Enable Vulkan and link `cynrc::vk` for GPU integration. The project does not currently provide a CMake install/export package; use its source targets. Continue with the [integration lifecycle](doc:integration).

---
id: troubleshooting
title: Troubleshooting
description: Resolve missing dependencies, invalid cache inputs and common GPU integration issues.
section: Guide
parent: overview
order: 3
revision: 3
---

## CyNNL not found {#cynnl}

Check that `CYNNL_DIR` contains CyNNL’s `CMakeLists.txt`, not a binary directory. Place source checkouts side by side or provide an absolute source path. CyNRC needs CyNNL 0.4.0 or later; to use an installed CyNNL package instead, pass `-DCYNRC_USE_INSTALLED_CYNNL=ON` and point `CMAKE_PREFIX_PATH` at it. Reconfigure after correcting the source path.

## Compiler, Ninja or Slang missing {#tools}

Run the CMake preset from a shell that can find the chosen compiler and Ninja. On Windows, use a Visual Studio developer shell. For Slang, provide `CYNNL_SLANGC_PATH` or allow the configured compiler download. CPU-only presets do not need Slang or a Vulkan SDK. A cached failed download may need a new build directory after network access is restored.

## Vulkan initialization or pipeline creation fails {#vulkan}

Read the returned `Status.message`. Check the driver’s Vulkan version, available device features and the features actually enabled at device creation. Select a supported inference/training backend. Cooperative matrix and vector support varies by device; keep an appropriate fallback. For the bundled executable, use `CYNRC_VK_DEVICE` to choose another compatible GPU.

## Output is dark, overbright or stale {#radiance}

Check valid masks and flags, world-space coordinates, normals, view directions, linear depth, linear albedo and radiance. Check buffer capacities and whether query append calls overflow. Verify that training suffixes are populated and optimization steps are actually recorded.

For raster GI, use matching indirect-only training and add direct lighting once. For inline shaders, record a compute-write to shader-read barrier after `recordTrain`: the inline buffers are the live training buffers. When a light is switched on or off, call [`notifySceneChange()`](doc:training#reset) and the old light fades in a few frames. After a scene replacement or incompatible coordinate change, reset the cache and supply new training data.

## Flickering, corrupted buffers or validation errors {#synchronization}

Check shared structure sizes, descriptor ranges and storage-buffer usage. Add memory dependencies from the host producer stages to CyNRC and from CyNRC to output consumers. Synchronize queue ownership and in-flight frames. Session storage is reused by recording operations, so unsynchronized overlap can overwrite counters or temporary data.

## GPU memory use is too high {#memory}

Name only the modes you record in `VkNrcCreateInfo::modes`, then reduce `maxQueries`, maximum raster dimensions and training capacities to the workload required. Use lower raster query resolution or a smaller preset. Recreate the session after changing capacities. See [performance](doc:performance#memory).

## Read the manual locally {#manual}

Download or clone the full repository and open `Documentation/Documentation.html` with its `DocData/` folder beside it. GitHub’s source-file view does not execute the reader. Both languages, search and the included images are local; no server or Node.js is required for reading.

Report reproducible library problems through the [issue tracker](https://github.com/MrMybal/CyNRC/issues), including the preset, build options, device/backend and a minimal example.

---
id: integration
title: Integrate a rendering engine
description: Create a non-owning Vulkan session and manage its resources and frame lifecycle.
section: Integration
order: 10
revision: 4
---

## Create the session {#create}

Include `cynrc/vk/session.hpp` and link `cynrc::vk`. The engine owns its Vulkan instance, device, queue and command pool. Keep the CyNNL context, Vulkan device and associated resources alive until the session is destroyed and all recorded GPU work has completed.

The following fragment runs after the engine has created the named Vulkan handles. Handle each error before accessing `value()`:

```cpp
cynnl::vk::ExternalVkContext ext{
    instance, physicalDevice, device, computeQueueFamily,
    vkGetInstanceProcAddr
};
auto contextResult = cynnl::vk::VkContext::create(ext);
if (!contextResult.ok()) { /* report contextResult.status().message */ return; }
auto context = std::move(contextResult.value());

cynrc::vk::VkNrcCreateInfo info{};
info.config = cynrc::NrcConfig::makePreset(cynrc::NrcPreset::Balanced);
auto sessionResult = cynrc::vk::VkNrcSession::create(context, info);
if (!sessionResult.ok()) { /* report sessionResult.status().message */ return; }
auto session = std::move(sessionResult.value());
```

Include `<utility>` for `std::move`. The return statements assume a `void` engine initialization function. When creating the device, enable what `cynnl::vk::queryDeviceRequirements()` reports (extensions and feature chain) and pass the enabled feature chain in `ExternalVkContext::enabledFeatureChain`; CyNNL 0.4 only uses the features that chain enables. `cynnl::vk::HeadlessHost` (target `cynnl::vk_headless`) does all of this for tools and tests.

Create one `VkContext` for the device and give the same one to every CyNNL-based library: CyNRC never creates a Vulkan instance, device or context of its own. The context carries the engine's choices: `allocationCallbacks` for every Vulkan object, `pipelineCache`, `shaderSource`, and `disableCooperativeVector` / `disableCooperativeMatrix` to force the common path. A fresh session already holds the weights of its seed: there is nothing to reset before the first frame.

## Shader programs {#spirv}

CyNRC compiles its compute programs at build time and never compiles a shader at run time. By default (`CYNRC_EMBED_SPIRV=ON`) the SPIR-V is embedded in `cynrc_vk`. An engine that compiles the programs itself, or ships them as files, builds with `CYNRC_EMBED_SPIRV=OFF` and gives them through a `cynnl::vk::IShaderBinarySource`:

```cpp
cynrc::vk::SpirvLibrary spirv;                    // or any IShaderBinarySource of the engine
auto loaded = spirv.loadDirectory("Shaders/CyNRC", /*requireAll=*/true);
if (!loaded.ok()) { /* report loaded.status().message */ return; }
info.shaderSource = &spirv;                       // read during create only
```

Each program is looked up in `VkNrcCreateInfo::shaderSource`, then in the context's `ExternalVkContext::shaderSource`, then in the embedded copy. Every CyNRC program name starts with `cynrc_`, so one engine-wide source can also serve CyNNL's programs. `cynrc::vk::spirvPrograms()` lists them (source, entry point, profile, options); `docs/BuildManifest.md` gives the full table. `cynrc_inline_eval_coopvec` is optional: without it, the CoopVec inline path is off.

## Allocate for your workload {#capacity}

`VkNrcCreateInfo` defaults to 262144 queries, 32768 training records, 65536 training vertices and a 1920 × 1080 maximum raster size. Size these fields for the workload you actually record. Inference is fused in CyNNL 0.4: its batch limit costs no scratch storage, so there is no inference chunk size to budget, and query and raster buffers scale with their configured capacities. A raster GI request larger than the configured raster size is refused with a `Status`. Set `maxFramesInFlight` when several frames are recorded before the first one completes, and `pipelineCache` to share a `VkPipelineCache` with the engine. `deviceAddressBuffers` makes the session's buffers reachable by device address ([inline guide](doc:inline#addresses)); `deterministicTraining` asks CyNNL for ordered reductions. `allocatedDeviceMemoryBytes()` reports what the session holds on the device.

`VkNrcCreateInfo::modes` names the modes the engine records: `kNrcModeQueries` (`recordResolveQueries`), `kNrcModeInlineEval` (`recordInlineEval`) and `kNrcModeRasterGi` (`recordRasterGi`). The default, `kNrcModeAll`, keeps them all. A mode left out allocates no buffer and builds no pipeline, and its recording method returns an error. With the default sizes, raster GI takes 166 MB of device memory and the queries 45 MB. Training, `inlineWeights()` and the device data are always available: an engine that evaluates the cache in its own shaders only can pass 0.

These are session capacities, not dynamic growth settings. Recreate the session for larger workloads. Match descriptor ranges, buffer usage flags and shared structure layouts.

## Record a frame {#frame}

```diagram
{"type":"flow","title":"Frame lifecycle","description":"Reset counters, produce queries and training suffixes, resolve lighting, then update the model.","nodes":[{"id":"begin","label":"Begin frame","x":0,"y":0},{"id":"engine","label":"Engine writes queries and suffixes","x":250,"y":0},{"id":"resolve","label":"Resolve lighting","x":500,"y":0},{"id":"train","label":"Train cache","x":750,"y":0}],"edges":[{"from":"begin","to":"engine"},{"from":"engine","to":"resolve"},{"from":"resolve","to":"train"}]}
```

Call `recordBeginFrame(cmd)` before the engine writes per-frame counters and records. Populate queries or G-buffer inputs, provide a Vulkan memory dependency from the producing stages, then call the chosen resolve method. Record `recordTrain(cmd)` after the engine has supplied valid training suffixes.

Every recording method returns a `Status`. When one fails (invalid slice, request over a capacity, CyNNL refusal) the command buffer may hold part of the frame: do not submit it. With `maxFramesInFlight` set, call `beginFrame(slot)` once per frame, after the frame that last used that slot has completed.

Recording methods append commands; the engine submits and synchronizes them. Internal barriers cover CyNRC’s own passes. The host still manages dependencies with its ray-tracing/graphics/transfer passes, output consumers and other queues. Do not reuse session storage concurrently across in-flight frames without synchronization; keep a session per independently executing workload when needed.

## Record without waiting {#record}

Nothing in the per-frame path submits or waits. Every transfer has a recording form that writes into a staging range the engine owns (`cynnl::vk::StagingRange`: a host-visible buffer slice and its mapped pointer, at least `uploadStagingBytes()` or `downloadStagingBytes()` bytes):

| Recording form | Synchronous form (tools, tests) |
| --- | --- |
| `recordUploadFromCpu(cmd, cpu, staging)` | `uploadFromCpu(queue, pool, cpu)` |
| `recordDownloadToCpu(cmd, stagingSlice)`, then `applyDownloadToCpu(data, bytes, cpu)` once the commands completed | `downloadToCpu(queue, pool, cpu)` |
| `recordResetCache(cmd, staging, seed)` | `resetCache(queue, pool, seed)` |
| `recordTrainStateReadback(cmd, dst)`, then `cynnl::vk::VkNetwork::decodeTrainState` | `readTrainState(queue, pool)` |
| `recordLossReadback(cmd, dst)` | `readLastLoss(queue, pool)` |

The staging range stays the engine's until the commands have completed. Both forms give the same weights.

## Determinism {#determinism}

To compare an image with a reference, the cache must not depend on the frames before it. `setWeightsFrozen(true)` turns the session into inference only: `recordTrain` records nothing but its timestamps, and weights, EMA, optimizer state and frame index stay exactly as they are. `recordResetCache(cmd, staging, seed)` restarts from a known state: the weights of a fresh session created with that seed. Together they make every frame reproducible.

## Units {#units}

CyNRC has no unit of its own. Positions, the scene box (`NrcConfig::aabbMin` / `aabbMax`, then `NrcSpaceParams`) and distances must share one frame and one unit, whatever they are. A host that renders in camera-relative coordinates (Cyveyl: camera-relative centimetres) gives the box in that frame every frame, with `setSpaceParams` before `recordBeginFrame`; it returns a `Status` and refuses an invalid box. The spread terms (`spreadTerminationC`) are ratios and need no conversion.

See [wavefront](doc:wavefront), [inline](doc:inline), [raster](doc:raster) and [training](doc:training) for the corresponding data contracts.

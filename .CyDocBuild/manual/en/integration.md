---
id: integration
title: Integrate a rendering engine
description: Create a non-owning Vulkan session and manage its resources and frame lifecycle.
section: Integration
order: 10
revision: 2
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
auto status = session.resetCache(queue, commandPool);
if (!status.ok()) { /* report status.message */ return; }
```

Include `<utility>` for `std::move`. The return statements assume a `void` engine initialization function. When creating the device, enable what `cynnl::vk::queryDeviceRequirements()` reports (extensions and feature chain) and pass the enabled feature chain in `ExternalVkContext::enabledFeatureChain`; CyNNL 0.3 only uses the features that chain enables. `cynnl::vk::HeadlessHost` (target `cynnl::vk_headless`) does all of this for tools and tests.

## Allocate for your workload {#capacity}

`VkNrcCreateInfo` defaults to 262144 queries, 32768 training records, 65536 training vertices and a 1920 × 1080 maximum raster size. Size these fields for the workload you actually record. Inference is fused in CyNNL 0.3: its batch limit costs no scratch storage, so there is no inference chunk size to budget, and query and raster buffers scale with their configured capacities. A raster GI request larger than the configured raster size is refused with a `Status`. Set `maxFramesInFlight` when several frames are recorded before the first one completes, and `pipelineCache` to share a `VkPipelineCache` with the engine.

These are session capacities, not dynamic growth settings. Recreate the session for larger workloads. Match descriptor ranges, buffer usage flags and shared structure layouts.

## Record a frame {#frame}

```diagram
{"type":"flow","title":"Frame lifecycle","description":"Reset counters, produce queries and training suffixes, resolve lighting, then update the model.","nodes":[{"id":"begin","label":"Begin frame","x":0,"y":0},{"id":"engine","label":"Engine writes queries and suffixes","x":250,"y":0},{"id":"resolve","label":"Resolve lighting","x":500,"y":0},{"id":"train","label":"Train cache","x":750,"y":0}],"edges":[{"from":"begin","to":"engine"},{"from":"engine","to":"resolve"},{"from":"resolve","to":"train"}]}
```

Call `recordBeginFrame(cmd)` before the engine writes per-frame counters and records. Populate queries or G-buffer inputs, provide a Vulkan memory dependency from the producing stages, then call the chosen resolve method. Record `recordTrain(cmd)` after the engine has supplied valid training suffixes.

Every recording method returns a `Status`. When one fails (invalid slice, request over a capacity, CyNNL refusal) the command buffer may hold part of the frame: do not submit it. With `maxFramesInFlight` set, call `beginFrame(slot)` once per frame, after the frame that last used that slot has completed.

Recording methods append commands; the engine submits and synchronizes them. Internal barriers cover CyNRC’s own passes. The host still manages dependencies with its ray-tracing/graphics/transfer passes, output consumers and other queues. Do not reuse session storage concurrently across in-flight frames without synchronization; keep a session per independently executing workload when needed.

See [wavefront](doc:wavefront), [inline](doc:inline), [raster](doc:raster) and [training](doc:training) for the corresponding data contracts.

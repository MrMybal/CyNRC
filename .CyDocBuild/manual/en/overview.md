---
id: overview
title: CyNRC
description: Neural radiance caching for C++20 rendering engines.
section: Guide
order: 0
revision: 2
---

## What CyNRC does {#purpose}

CyNRC learns a radiance cache while a renderer traces training paths. Rendering paths can query that cache instead of tracing every remaining bounce. The library uses CyNNL for encodings, neural networks, optimization and exponential moving averages (EMA).

The engine supplies geometry, materials, lighting, path sampling and Vulkan resources. CyNRC supplies the cache, query resolution, training-target construction and optional raster GI reconstruction. A CPU implementation provides the same concepts without Vulkan.

## Choose an integration {#modes}

| Your renderer | Entry point | Guide |
| --- | --- | --- |
| Batched or wavefront path tracer | `VkNrcSession::recordResolveQueries` | [Wavefront queries](doc:wavefront) |
| Shader that needs a direct cache lookup | `import cynrc;` or `import cynrc_coopvec;` | [Inline shaders](doc:inline) |
| Raster renderer with a G-buffer | `VkNrcSession::recordRasterGi` | [Raster GI](doc:raster) |
| CPU integration | `CpuNrcSession` | [Public API](doc:public-api#cpu) |

## Cornell Box example {#example}

The bundled compute renderer produces these images from a Cornell Box. The first is a one-bounce image, the second uses the cache after 30 frames, and the third is an eight-bounce reference at 256 samples per pixel. All three are actual renderer outputs at 512 × 512.

```image
{"id":"direct","src":"assets/cornell-direct.png","alt":"One-bounce Cornell Box with weak indirect illumination","controls":"minimal"}
```

```image
{"id":"cache","src":"assets/cornell-cache.png","alt":"Cornell Box using CyNRC after 30 training frames, with indirect illumination and color bleeding","controls":"minimal","compare":"assets/cornell-reference.png","labels":["CyNRC frame 30","Eight-bounce reference"]}
```

Use the [quick start](doc:quickstart) to build the library and reproduce the scene. The [configuration guide](doc:configuration) explains the three presets and radiometric conventions.

## Version and scope {#scope}

This manual describes CyNRC 0.2.0. The project is distributed as source; no standalone application or prebuilt SDK is supplied here. GPU capabilities and performance depend on the enabled Vulkan features and CyNNL backend. Consult [troubleshooting](doc:troubleshooting) and the [license index](doc:license) before integrating a distribution.

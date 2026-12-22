---
id: performance
title: Performance and quality
description: Reproduce GPU timings and compare cache output with the bundled reference renderer.
section: Reference
order: 21
revision: 4
---

## Measurement method {#method}

The following representative measurements use the bundled `cynrc-bench`, an NVIDIA GeForce RTX 3090, `GpuCoopVec` inference and `GpuCoopMat` training. Durations use Vulkan timestamps, the median of seven runs after three warmups, with device-local buffers. They describe this workload and device, not a frame-time guarantee for another renderer.

```sh
./build/vk-release/bench/cynrc-bench --only-bench
```

1080p means 1920 × 1080; 1440p means 2560 × 1440. Timing includes the listed passes and excludes the host engine’s geometry, G-buffer generation, direct lighting and presentation.

## Wavefront resolve {#wavefront}

Total time includes query preparation, CyNNL inference and compositing.

| Preset | 1080p total (ms) | 1440p total (ms) |
| --- | ---: | ---: |
| Ultra | 4.676 | 8.446 |
| Balanced | 3.752 | 6.831 |
| Lite | 1.496 | 2.445 |

## Online training {#training}

These runs use 16384 training samples per step for every preset, including Lite.

| Preset | 1 step (ms) | 2 steps (ms) | 4 steps (ms) |
| --- | ---: | ---: | ---: |
| Ultra | 0.689 | 1.216 | 2.268 |
| Balanced | 0.573 | 1.007 | 1.871 |
| Lite | 0.317 | 0.540 | 0.987 |

## Raster GI {#raster}

Total time includes G-buffer packing, inference and reconstruction/remodulation. Half and Quarter divide each image dimension.

| Preset | Resolution | Full (ms) | Half (ms) | Quarter (ms) |
| --- | --- | ---: | ---: | ---: |
| Ultra | 1080p | 4.531 | 1.199 | 0.457 |
| Ultra | 1440p | 7.696 | 2.043 | 0.757 |
| Balanced | 1080p | 3.665 | 1.045 | 0.421 |
| Balanced | 1440p | 6.282 | 1.946 | 0.669 |
| Lite | 1080p | 1.457 | 0.551 | 0.297 |
| Lite | 1440p | 2.532 | 0.920 | 0.477 |

## Cornell Box image quality {#quality}

At 512 × 512 with Balanced and the bundled eight-bounce, 256-SPP reference, the example gives 20.231 dB PSNR for one bounce, 29.532 dB for PT + CyNRC at frame 30, and 30.434 dB at frame 40 after the dynamic-light change. The indirect-only raster output reaches 34.667 dB at Full and 35.027 dB at Quarter with bilateral reconstruction, compared with the indirect reference.

These values refer to the example scene and its sampling/training settings. Scene complexity, noise, training coverage, precision and backend affect quality. Use the [example command](doc:quickstart#render) and inspect the images, especially geometric edges and newly visible regions.

## Memory and backend choices {#memory}

Leave out the modes you do not record ([`VkNrcCreateInfo::modes`](doc:integration#capacity)), then size query and raster capacities for actual use: with CyNNL’s fused inference they, not inference scratch storage, set the memory cost. For raster GI, lowering query resolution usually saves more inference work than optimizing the small packing/compositing passes. Inline shaders read the live training buffers, so they add no synchronization cost beyond one barrier after training.

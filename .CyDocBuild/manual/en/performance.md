---
id: performance
title: Performance and quality
description: Reproduce GPU timings and compare cache output with the bundled reference renderer.
section: Reference
order: 21
revision: 1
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
| Ultra | 9.798 | 17.234 |
| Balanced | 6.166 | 11.677 |
| Lite | 2.813 | 5.337 |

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
| Ultra | 1080p | 13.571 | 3.486 | 1.035 |
| Ultra | 1440p | 24.660 | 6.606 | 1.754 |
| Balanced | 1080p | 10.012 | 2.537 | 0.797 |
| Balanced | 1440p | 18.449 | 4.502 | 1.320 |
| Lite | 1080p | 4.223 | 1.179 | 0.439 |
| Lite | 1440p | 7.508 | 2.101 | 0.728 |

## Cornell Box image quality {#quality}

At 512 × 512 with Balanced and the bundled eight-bounce, 256-SPP reference, the example gives 19.994 dB PSNR for one bounce, 29.095 dB for PT + CyNRC at frame 30, and 30.339 dB at frame 40 after the dynamic-light change. The indirect-only raster output reaches 33.848 dB at Full and 34.133 dB at Quarter with bilateral reconstruction, compared with the indirect reference.

These values refer to the example scene and its sampling/training settings. Scene complexity, noise, training coverage, precision and backend affect quality. Use the [example command](doc:quickstart#render) and inspect the images, especially geometric edges and newly visible regions.

## Memory and backend choices {#memory}

Reduce inference chunk size when CyNNL scratch storage dominates memory, and size query/raster capacities for actual use. Chunking does not remove the full-sized host-facing buffers. For raster GI, lowering query resolution usually saves more inference work than optimizing the small packing/compositing passes. Inline snapshots add synchronization overhead; measure their refresh cost separately.

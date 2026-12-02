---
id: wavefront
title: Wavefront path tracing
description: Append surface queries and accumulate cached radiance into an HDR buffer.
section: Integration
parent: integration
order: 11
revision: 1
---

## Produce queries {#queries}

Bind `queryBuffer()` as `RWStructuredBuffer<NrcQuery>` and `queryCountBuffer()` as a one-element uint counter. After `recordBeginFrame`, the engine’s shader imports `cynrc` and calls `cynrcAppendQuery(query, queries, queryCount, maxQueries)` for paths terminated at the cache.

Each query contains world position, view direction toward the previous vertex, surface normal, roughness, diffuse/specular albedo, pixel index and accumulated path throughput. Set `kNrcQueryFlagValid` in C++ or `CYNRC_QUERY_FLAG_VALID` in Slang. Keep pixel indices below `maxPixels`.

The append helper returns `CYNRC_INVALID_INDEX` if capacity is exceeded. It still increments the counter; downstream passes clamp their work, but the omitted query contributes no cached lighting. Size buffers and monitor workload so valid paths are not lost.

## Terminate paths {#spread}

The spread heuristic estimates when a path footprint is broad enough for the cache. Maintain the square root of the accumulated spread, not the squared area:

```hlsl
import cynrc;

float a0 = cynrcComputePrimarySpread(primaryHitDistance, absCosPrimary);
float spreadSqrt = 0.0;
// For each subsequent segment:
spreadSqrt = cynrcUpdatePathSpread(spreadSqrt, segmentDistance, bsdfPdf, absCosTheta);
bool useCache = cynrcShouldTerminatePath(spreadSqrt, a0, space.spreadTerminationC);
```

The named geometry and sampling values come from the engine’s path tracer. Rendering paths and training suffixes have different roles: retain sampled suffix paths to teach the cache the lighting that rendering paths omit.

## Resolve lighting {#resolve}

After making engine writes visible, record:

```cpp
session.recordResolveQueries(cmd, hdrFramebuffer, width * height, true);
session.recordTrain(cmd);
```

`hdrFramebuffer` is a `cynnl::vk::BufferSlice` of `float4` pixels. The pass prepares canonical inputs, evaluates CyNNL using EMA weights by default, remodulates radiance and accumulates throughput × prediction into each pixel. It does not clear the host framebuffer.

The optional `useAtomicAccum` parameter defaults to true. Use non-atomic accumulation only when the engine guarantees no conflicting writes. Provide the enabled float atomic capability needed by the selected path. Keep output synchronization and queue ownership in the host renderer.

---
id: inline
title: Inline Slang queries
description: Bind a synchronized weight snapshot and evaluate the cache inside a host shader.
section: Integration
parent: integration
order: 12
revision: 1
---

## Synchronize the weights {#weights}

Use the public modules from `shaders/public/` and add CyNNL’s public shader directory to Slang’s include paths. Before binding weights in an engine shader, call `syncInlineWeights(queue, commandPool, useEma)` and check its `Status`. Then obtain `inlineWeights()` and verify `valid`.

The current synchronization downloads network data to the CPU and uploads a snapshot. It is not a live, zero-copy view of the training weights. Choose a suitable refresh cadence, synchronize with outstanding GPU work and refresh after training when the shader needs newer weights.

## FP16 lookup {#fp16}

Bind the returned `slices`, `gridLevels`, `encParams`, `layers` and `fp16Params` buffers to matching CyNNL descriptor types. Pass `sliceCount`, `paddedEncDim`, `numLayers`, the shared `NrcSpaceParams` and matching `CynnlActivationParams`:

```hlsl
import cynrc;

float3 cachedRadiance = cynrcEvalInlineFp16(
    position, viewDir, normal, roughness, kd, ks, space,
    sliceCount, paddedEncDim, numLayers,
    gSlices, gGridLevels, gEncParams, gLayers, gFp16MlpParams, actParams);
```

This is a shader integration fragment; the engine declares and binds the named buffers and surface values. The result is radiance after reflectance remodulation. Apply the rendering path’s throughput once.

## Cooperative vectors {#coopvec}

Use `import cynrc_coopvec;` and `cynrcEvalInlineCoopVec<HidN>` only for a compatible, enabled cooperative-vector path. Choose `HidN` from the network’s hidden width and bind `coopLayers`, `coopWeights` and `coopBiases` in addition to the encoding data. The current snapshot uses row-major weights (`useCoopVecOptimalLayout = false`).

`supportsInlineCoopVec()` exposes session support. Keep the FP16 path for devices without the required extension. `recordInlineEval()` provides the library’s compute-dispatch alternative for a buffer of `NrcQuery` samples; it also uses the synchronized snapshot.

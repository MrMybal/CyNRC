---
id: raster
title: Raster global illumination
description: Query an indirect-only cache from a G-buffer at full, half or quarter resolution.
section: Integration
parent: integration
order: 13
revision: 3
---

## Prepare inputs {#gbuffer}

Create the session with `cacheIndirectOnly = true` for an indirect-light output. Supply training suffixes covering the scene; a G-buffer query alone does not train the network. Set the maximum raster dimensions in `VkNrcCreateInfo` before creation.

`RasterGiInputs` contains four `BufferSlice` values, each holding `width × height` linear `float4` elements:

| Buffer | xyz | w |
| --- | --- | --- |
| `gbufferPosRough` | World position | Roughness |
| `gbufferNormalValid` | Surface normal | Valid mask, greater than zero for a surface |
| `gbufferDiffuseDepth` | Diffuse albedo | Linear depth |
| `gbufferSpecular` | Specular albedo | Unused |

Set `cameraPos` in the same world coordinates. Make the G-buffer producer’s writes visible to compute before recording the query.

## Record the query {#query}

```cpp
cynrc::vk::RasterGiInputs inputs{};
inputs.gbufferPosRough = positionRoughness;
inputs.gbufferNormalValid = normalValidity;
inputs.gbufferDiffuseDepth = diffuseDepth;
inputs.gbufferSpecular = specular;
inputs.cameraPos = cameraPosition;
inputs.width = width;
inputs.height = height;
inputs.resolution = cynrc::vk::RasterGiResolution::Quarter;
session.recordRasterGi(cmd, inputs, indirectOutput);
```

The named slices are host buffers. `indirectOutput` holds `float4[width × height]`. Composite this indirect radiance with direct lighting in the host renderer.

## Select resolution {#resolution}

`Full`, `Half` and `Quarter` divide each image dimension by 1, 2 and 4. Quarter resolution therefore uses about one sixteenth as many network queries. Only low-resolution pixels with a valid G-buffer sample reach the network: the query pass compacts them on the GPU and inference is dispatched indirectly, so background or masked pixels cost no MLP work. Lower-resolution modes use depth- and normal-aware bilateral reconstruction in demodulated space, followed by full-resolution albedo remodulation.

`bilateralDepthSigma` defaults to 0.05 and `bilateralNormalPower` to 32. The depth sigma is a relative difference: the result does not depend on the unit of length. Where no low-resolution sample is similar enough, the pixel takes the valid neighbour that looks most like it, and 0 when there is none. Inspect geometry edges, thin surfaces and disocclusions; texture detail and geometric detail have different reconstruction limits. Compare against Full when diagnosing artifacts.

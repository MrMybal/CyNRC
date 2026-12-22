---
id: configuration
title: Configure the cache
description: Choose a preset, scene mapping, radiometry and training budget.
section: Guide
parent: overview
order: 2
revision: 4
---

## Presets {#presets}

Create a configuration with `NrcConfig::makePreset(preset, sceneMin, sceneMax)` and check `validateNrcConfig(config)` after changing fields. Presets describe model sizes rather than guaranteed performance on a class of device.

| Preset | Position encoding | Other inputs | Encoded / padded dimensions | Hidden layers |
| --- | --- | --- | --- | --- |
| Ultra | HashGrid3D, 12 levels × 2 features | SH3 view + SH3 normal + OneBlob8 roughness + 6 albedo values | 56 / 64 | 4 × 64 |
| Balanced | HashGrid3D, 10 levels × 2 features | SH3 view + SH2 normal + OneBlob8 roughness + 6 albedo values | 47 / 48 | 3 × 64 |
| Lite | TriangleWave, 6 frequencies, or HashGrid3D 8 levels × 2 features | SH2 view + 3 normal values + OneBlob4 roughness + 3 diffuse values | 32 / 32 with TriangleWave | 2 × 32 |

`liteUseHashGrid` selects the optional Lite hash grid. CyNNL builds the encodings and MLP from this configuration.

## Scene mapping {#space}

`AabbLinear` maps the supplied scene box into normalized coordinates. Use meaningful bounds that cover the geometry. `SphericalContraction` and `LogContraction` support unbounded coordinates around the configured scene center; set a positive `contractionRadius`. C++ `normalizeScenePosition` and Slang `cynrcNormalizePosition` use matching conventions.

`toSpaceParams()` converts spatial and radiometric settings into the shared GPU structure. `setSpaceParams()` updates these values in a session. It returns a `Status`: a box that is empty or not finite, a radius, an epsilon or a clamp that is not positive, or an unknown mapping mode is refused, and the session keeps its previous values. `validateSpaceParams()` applies the same rules without a session. Changing the coordinate interpretation can make old learned weights inappropriate; use `resetCache()` for scene cuts or major changes.

## Radiance conventions {#radiometry}

Reflectance factorization is enabled by default. Training divides each radiance channel by its reflectance factor plus `demodEpsilon`; queries multiply the prediction by the same `factor + demodEpsilon`, so the round trip is exact. A channel whose reflectance is zero stays black after remodulation. The C++ `remodulateRadiance` and Slang `cynrcRemodulateRadiance` helpers take the epsilon explicitly; pass `NrcSpaceParams::demodEpsilon`. Supply linear radiance and albedo, rather than display-encoded RGB.

Use `cacheIndirectOnly = false` for total-radiance path-tracing queries. For a raster indirect-light buffer, set `cacheIndirectOnly = true` before creating the session and construct matching training data. Add the returned indirect lighting to the renderer’s direct lighting once. This option changes training-target resolution; it cannot turn an already trained total-radiance model into an indirect-only model.

## Training budget {#training}

| Field | Default | Meaning |
| --- | --- | --- |
| `trainBatchSize` | 16384 | Samples per optimization step |
| `trainStepsPerFrame` | 2 | Steps when no explicit override is supplied |
| `maxSuffixBounces` | 4 | Maximum training suffix length, excluding the bootstrap terminal (the bundled GPU Cornell renderer accepts up to `kCornellGpuMaxSuffixBounces` = 6) |
| `bootstrapMinTrainSteps` | 1 | Warmup before cache bootstrap |
| `learningRate` / `encodingLearningRate` | 0.01 / 0.02 | MLP and encoding learning rates |
| `enableEma` / `emaDecay` | true / 0.99 | Smoothed inference weights |
| `maxTrainRadiance` | 100 | HDR target/prediction clamp |
| `demodEpsilon` | 0.01 | Demodulation floor |

Use [training and reset](doc:training) to construct suffixes. GPU buffer capacities, frames in flight and the pipeline cache belong to `VkNrcCreateInfo`, separate from `NrcConfig`.

`makePreset(Lite)` reduces the batch size to 8192, steps per frame to 1 and EMA decay to 0.96. Ultra and Balanced keep the values in the table.

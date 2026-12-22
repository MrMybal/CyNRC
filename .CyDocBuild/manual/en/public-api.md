---
id: public-api
title: Public API
description: Public headers, core session operations, Vulkan recording and shared GPU data layouts.
section: Reference
kind: api
order: 20
revision: 4
---

## CPU session {#cpu}

Include `cynrc/core/cpu_session.hpp`. `CpuNrcSession::create(const NrcConfig&)` returns `Result<CpuNrcSession>`. Check `ok()` and read `status().message` on failure before moving its value.

```cpp
#include "cynrc/core/cpu_session.hpp"
#include <iostream>
#include <utility>

int main() {
    auto config = cynrc::NrcConfig::makePreset(cynrc::NrcPreset::Lite);
    auto result = cynrc::CpuNrcSession::create(config);
    if (!result.ok()) {
        std::cerr << result.status().message << '\n';
        return 1;
    }
    auto session = std::move(result.value());
    cynrc::NrcSurfaceSample surface{};
    const cynrc::Vec3 radiance = session.querySurface(surface);
    std::cout << radiance.x << ' ' << radiance.y << ' ' << radiance.z << '\n';
}
```

This example checks construction and querying; a new model has not learned scene lighting. Supply [training suffixes](doc:training) to obtain meaningful predictions.

| Method | Input and output contract |
| --- | --- |
| `querySurface(sample, useEma, precision)` | One `NrcSurfaceSample`; returns remodulated `Vec3` radiance |
| `querySurfaces(samples, outRadiance, remodulate, useEma, precision)` | Output span must hold one `Vec3` per sample; choose demodulated or remodulated results |
| `resolveQueries(queries, hdrFramebuffer, useEma, precision)` | Adds contributions at valid query pixel indices; does not clear the framebuffer |
| `resolveTrainingTargets(records, vertices, allowBootstrap)` | Returns `ResolvedTrainingData`: 16 floats per input and 3 per target, with sample counts |
| `resolveAndTrain(records, vertices, stepsOverride)` | Runs optimization and returns sample, bootstrap, step and loss statistics |
| `resetCache(newSeed)` | Reinitializes weights and counters; zero uses the configured seed; returns `Status` |
| `setSpaceParams(params)` | Updates shared spatial and radiometric settings; returns `Status` and keeps the old ones when they are invalid |
| `notifySceneChange(intensity, frames)` / `sceneReaction()` | Makes the next training calls forget the old light faster ([training](doc:training#reset)); returns `Status` |

## Vulkan session {#vulkan}

Include `cynrc/vk/session.hpp`. `VkNrcSession::create(const VkContext&, const VkNrcCreateInfo&)` returns a movable, noncopyable session. Its context is non-owning. Every method reports errors through `Result` or `Status`, recording methods included: do not submit a command buffer whose recording failed. Recording still requires correctly synchronized resources.

| Method | Purpose |
| --- | --- |
| `recordBeginFrame(cmd)` | Resets per-frame query, record and vertex counters |
| `recordResolveQueries(cmd, hdrFramebuffer, maxPixels, useEma, useAtomicAccum, profiler, tsBaseIdx)` | Resolves Mode 1 queries into a `float4` pixel buffer |
| `recordTrain(cmd, stepsOverride, profiler, tsBaseIdx)` | Resolves targets and records optimization steps |
| `recordResolveTrainingOnly(cmd, allowBootstrap, profiler, tsBaseIdx)` | Resolves targets without optimization |
| `beginFrame(slot)` | Selects the frame slot when `maxFramesInFlight` is set |
| `inlineWeights(useEma)` | Returns the live CyNNL buffers and descriptor for inline shaders |
| `recordInlineEval(cmd, samplesBuf, outRadBuf, sampleCount, preferCoopVec, useEma)` | Evaluates `NrcQuery` samples into `float4` radiance |
| `recordRasterGi(cmd, gbuf, indirectGiOut, useEma, profiler, tsBaseIdx)` | Resolves G-buffer inputs and reconstructs raster GI |
| `uploadFromCpu(queue, pool, cpu)` / `downloadToCpu(queue, pool, cpu)` | Transfers compatible session network state |
| `resetCache(queue, pool, newSeed)` | Reinitializes GPU cache state |
| `recordUploadFromCpu(cmd, cpu, staging)` / `recordDownloadToCpu(cmd, staging)` + `applyDownloadToCpu(data, bytes, cpu)` | The same transfers, recorded: no queue, no wait (`uploadStagingBytes()`, `downloadStagingBytes()`) |
| `recordResetCache(cmd, staging, seed)` | Recorded reinitialization: the weights of a fresh session with `seed` |
| `recordTrainStateReadback(cmd, dst)` | Copies the CyNNL train state (`kTrainStateBytes`) for `VkNetwork::decodeTrainState` |
| `setWeightsFrozen(frozen)` / `weightsFrozen()` | Inference only: `recordTrain` leaves weights, EMA and optimizer state untouched |
| `deviceData(useEma)` / `deviceDataAddress()` / `deviceDataBuffer()` | The `NrcDeviceData` block (sessions created with `deviceAddressBuffers`) |
| `setSpaceParams(params)` | Same contract as the CPU session; call it before `recordBeginFrame` |
| `notifySceneChange(intensity, frames)` / `sceneReaction()` | Same contract as the CPU session; counts `recordTrain` calls |
| `modes()` | The modes the session was created with (`VkNrcCreateInfo::modes`) |
| `activeInferBackend()` / `activeTrainBackend()` | CyNNL backends in use (`cynnl::executionBackendName`) |
| `allocatedDeviceMemoryBytes()` | Device memory held by the session and its network |
| `readLastLoss(queue, pool)` | Reads the last loss as `Result<float>`; synchronous |
| `readTotalTrainSteps(queue, pool)` / `readTrainState(queue, pool)` | Reads the optimizer step counter or the CyNNL train state; synchronous |
| `recordLossReadback(cmd, dst)` | Copies the last loss into `dst` without waiting |

Optional profiling uses four timestamp slots starting at `tsBaseIdx` for each documented profiled pass. Accessor slices refer to session-owned buffers; do not destroy them independently.

## Data layout {#layout}

Include `cynrc/core/records.hpp`. The C++ structures use 16-byte alignment and match the public Slang module:

| Structure | Size | Purpose |
| --- | --- | --- |
| `NrcSpaceParams` | 48 bytes | Scene normalization, demodulation, clamp and spread settings |
| `NrcQuery` | 96 bytes | Surface sample, pixel index, flags and accumulated throughput |
| `NrcTrainVertex` | 112 bytes | Surface sample, direct radiance and local bounce weight |
| `NrcTrainRecord` | 16 bytes | Vertex range, terminal vertex and bootstrap flags |

Canonical input contains 16 floats: normalized position [0–2], view direction [3–5], normal [6–8], roughness [9], diffuse albedo [10–12] and specular albedo [13–15]. Output contains three radiance channels. Preserve layouts, flags and descriptor types across the engine boundary.

## Math and Slang helpers {#shaders}

Include `cynrc/core/math.hpp` for normalization, spread, radiance factorization, sanitization and input packing. Matching Slang names use the `cynrc` prefix, for example `normalizeScenePosition` / `cynrcNormalizePosition` and `updatePathSpread` / `cynrcUpdatePathSpread`.

`import cynrc;` exports shared structures (`NrcDeviceData` included), flags, append/reservation helpers (bound buffers or `…At` by device address), input packing, `cynrcEvalInline` and `cynrcEvalInlineFp16`. `import cynrc_coopvec;` adds the CoopVec overloads of `cynrcEvalInline` (same call) and `cynrcEvalInlineCoopVec`. `cynrc/vk/shader_source.hpp` lists the compute programs and provides `SpirvLibrary`. See the [inline guide](doc:inline) for weights and feature requirements.

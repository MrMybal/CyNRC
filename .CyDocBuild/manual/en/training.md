---
id: training
title: Train and reset
description: Construct training suffixes, bootstrap their targets and reset after scene changes.
section: Integration
parent: integration
order: 14
revision: 3
---

## Record path suffixes {#suffixes}

The engine traces selected training suffixes alongside rendering paths. Store contiguous `NrcTrainVertex` elements and an `NrcTrainRecord` containing `vertexOffset` and `vertexCount`. Keep both within allocated capacity and `maxSuffixBounces`.

Each vertex stores its surface sample, `directRadiance` (direct/emitted scattered radiance toward the previous vertex) and `bounceThroughput` (the local BSDF × cosine / PDF weight toward the next vertex). These are local weights, distinct from a query’s accumulated camera-path throughput.

Each vertex must be the surface reached from the previous one through its `bounceThroughput`: never skip a bounce between two stored vertices. A path that ends with a zero BSDF weight or below the surface ends the suffix. Set valid vertex flags. For a suffix ending with a cache estimate, set the record’s bootstrap flag and point `terminalVertex` at the valid terminal surface. For an explicitly terminated path without bootstrap, leave that flag unset. GPU helpers `cynrcReserveTrainVertices` and `cynrcAppendTrainRecord` reserve space and return `CYNRC_INVALID_INDEX` on overflow; check this before writing.

## Resolve and optimize {#resolve}

The target resolver walks each suffix backward using `L_i = direct_i + weight_i * L_(i+1)`. It can evaluate the terminal surface with EMA weights, demodulates targets, filters non-finite values and clamps HDR radiance. Indirect-only configuration removes the local direct component from the training target.

GPU `recordTrain(cmd, stepsOverride)` records bootstrap, target resolution, deterministic batch preparation and CyNNL Adam/EMA steps. Zero means use `trainStepsPerFrame`. `recordResolveTrainingOnly(cmd, allowBootstrap)` exposes target construction without optimization. These commands require the engine’s training writes to be visible first.

CPU `resolveAndTrain(records, vertices, stepsOverride)` performs the corresponding process and returns `NrcTrainStats`. `resolveTrainingTargets(records, vertices, allowBootstrap)` returns packed inputs and targets without an optimizer step. Use `sampleCount` and `bootstrapCount` to interpret the resulting arrays.

## Reset and adapt {#reset}

For moving lights, continue providing representative suffixes so online learning can adapt. Use `resetCache()` when old weights are no longer relevant, such as a scene replacement or a large change in spatial mapping. On Vulkan, supply a valid queue and command pool and synchronize access with the engine.

When the light changes abruptly (a lamp switched, a door opened), call `notifySceneChange(intensity, frames)` on the session. The next `frames` training calls (8 by default) run more optimizer steps (at intensity 1, 8 instead of 2 with Ultra and Balanced, or 1 with Lite) and average the weights over the last few steps only. In a test scene where a lamp lighting 10 % of the space is switched off, 14 % of its light is left in the cache after 4 frames instead of 89 %. Those calls cost more, and the rest of the scene is noisier while they last. Send more suffixes where the light changed if you can. A new call extends a reaction in progress, frozen weights suspend it, and a reset ends it. An explicit `stepsOverride` keeps its number of steps.

`bootstrapMinTrainSteps` delays automatic bootstrap during initial learning. EMA smooths inference weights but can slow reaction to abrupt changes. Tune it together with sample coverage, learning rate and steps per frame, rather than expecting a fixed convergence time.

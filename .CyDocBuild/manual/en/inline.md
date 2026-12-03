---
id: inline
title: Inline Slang queries
description: Bind the live CyNNL weight buffers and evaluate the cache inside a host shader.
section: Integration
parent: integration
order: 12
revision: 2
---

## Bind the weights {#weights}

Use the public modules from `shaders/public/` and add CyNNL’s public shader directory to Slang’s include paths (`cynnl_add_slang_shader()` does both when `CYNNL_SLANG_INCLUDE_DIRS` lists `shaders/public`). `inlineWeights(useEma)` returns an `InlineWeightBuffers`: a `desc` slice holding one `CynnlInlineEvalDesc`, and `network`, the CyNNL inline bindings. Check `valid` before binding.

These are the live network buffers of CyNNL’s inline contract, not a copy: every `recordTrain` leaves them up to date and nothing has to be synchronized. When a shader reads them in the same queue after training, record a `COMPUTE_SHADER / SHADER_STORAGE_WRITE → <shader stage> / SHADER_STORAGE_READ` barrier first. The session keeps one descriptor per weight set (EMA and master), so the `desc` slice of one call stays valid for the session’s lifetime.

## FP16 lookup {#fp16}

Bind `network.forPath(cynnl::vk::InlinePath::Fp16)` in order: encoding slices, grid levels, FP16 encoding parameters, MLP layers and FP16 MLP parameters. Read the descriptor from the `desc` slice (`StructuredBuffer<CynnlInlineEvalDesc>` or `ConstantBuffer<CynnlInlineEvalDesc>`) and pass the shared `NrcSpaceParams`:

```hlsl
import cynrc;

StructuredBuffer<CynnlInlineEvalDesc> gDesc;

float3 cachedRadiance = cynrcEvalInlineFp16(
    position, viewDir, normal, roughness, kd, ks, space, gDesc[0],
    gSlices, gGridLevels, gEncParamsFp16, gLayers, gMlpFp16);
```

This is a shader integration fragment; the engine declares and binds the named buffers and surface values. The activation, layer count and encoding width come from the descriptor. The result is radiance after reflectance remodulation. Apply the rendering path’s throughput once.

## Cooperative vectors {#coopvec}

Use `import cynrc_coopvec;` and `cynrcEvalInlineCoopVec` only when `supportsInlineCoopVec()` is true: the device exposes `VK_NV_cooperative_vector`, the configuration fits CyNNL’s CoopVec evaluator and the CoopVec buffers follow training (`InlineWeightBuffers::coopVecLive`). Compile with the `spvCooperativeVectorNV` capability and SPIR-V 1.6. Bind `network.forPath(cynnl::vk::InlinePath::CoopVec)`: encoding slices, grid levels, FP16 encoding parameters, CoopVec layers, weights and biases. The weight layout, row-major or inference-optimal, comes from the descriptor.

Keep the FP16 path for other devices. `recordInlineEval(cmd, samples, out, count, preferCoopVec, useEma)` provides the library’s compute-dispatch alternative for a buffer of `NrcQuery` samples; it reads the same live buffers and starts with its own compute-to-compute barrier.

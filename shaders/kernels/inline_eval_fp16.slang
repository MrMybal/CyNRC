// Copyright (c) 2026 CyNRC Contributors
// SPDX-License-Identifier: MIT
//
// Mode 2 (Inline Slang) reference kernel invoking `cynrcEvalInlineFp16` from `import cynrc;`.

module inline_eval_fp16;

import cynrc;

struct InlineEvalPC {
    NrcSpaceParams space; // 48 bytes
    uint  sampleCount;
    uint  sliceCount;
    uint  paddedEncDim;
    uint  numLayers;

    float leakyAlpha;
    float softplusBeta;
    float safeExpMaxLog;
    uint  pad0;
}; // 80 bytes

[[vk::push_constant]]
ConstantBuffer<InlineEvalPC> pc;

[[vk::binding(0, 0)]] StructuredBuffer<NrcQuery>               gSamples;
[[vk::binding(1, 0)]] StructuredBuffer<CynnlEncodingSliceDesc> gSlices;
[[vk::binding(2, 0)]] StructuredBuffer<CynnlGridLevelDesc>     gGridLevels;
[[vk::binding(3, 0)]] StructuredBuffer<float>                  gEncParams;
[[vk::binding(4, 0)]] StructuredBuffer<CynnlLayerDesc>         gLayers;
[[vk::binding(5, 0)]] ByteAddressBuffer                        gFp16Params;
[[vk::binding(6, 0)]] RWStructuredBuffer<float4>               gOutRadiance;

[shader("compute")]
[numthreads(64, 1, 1)]
public void mainInlineEvalFp16(uint3 dtid : SV_DispatchThreadID) {
    uint idx = dtid.x;
    if (idx >= pc.sampleCount) {
        return;
    }

    NrcQuery q = gSamples[idx];
    CynnlActivationParams ap;
    ap.leakyAlpha = pc.leakyAlpha;
    ap.softplusBeta = pc.softplusBeta;
    ap.safeExpMaxLog = pc.safeExpMaxLog;

    float3 rad = cynrcEvalInlineFp16(
        q.position, q.viewDir, q.normal, q.roughness,
        q.diffuseAlbedo, q.specularAlbedo,
        pc.space, pc.sliceCount, pc.paddedEncDim, pc.numLayers,
        gSlices, gGridLevels, gEncParams, gLayers, gFp16Params, ap);

    gOutRadiance[idx] = float4(rad, 1.0);
}

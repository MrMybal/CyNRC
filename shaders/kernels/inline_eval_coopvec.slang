// Copyright (c) 2026 CyNRC Contributors
// SPDX-License-Identifier: MIT
//
// Mode 2 (Inline Slang CoopVec) kernel invoking `cynrcEvalInlineCoopVec<HidN>` from `import cynrc_coopvec;`.

module inline_eval_coopvec;

import cynrc_coopvec;

struct InlineEvalCoopVecPC {
    NrcSpaceParams space; // 48 bytes
    uint  sampleCount;
    uint  sliceCount;
    uint  paddedEncDim;
    uint  numLayers;

    uint  hiddenWidth;
    uint  useOptimalLayout;
    float leakyAlpha;
    float softplusBeta;

    float safeExpMaxLog;
    uint  pad0;
    uint  pad1;
    uint  pad2;
}; // 96 bytes

[[vk::push_constant]]
ConstantBuffer<InlineEvalCoopVecPC> pc;

[[vk::binding(0, 0)]] StructuredBuffer<NrcQuery>               gSamples;
[[vk::binding(1, 0)]] StructuredBuffer<CynnlEncodingSliceDesc> gSlices;
[[vk::binding(2, 0)]] StructuredBuffer<CynnlGridLevelDesc>     gGridLevels;
[[vk::binding(3, 0)]] StructuredBuffer<float>                  gEncParams;
[[vk::binding(4, 0)]] StructuredBuffer<CynnlCoopLayerMeta>     gCoopLayers;
[[vk::binding(5, 0)]] ByteAddressBuffer                        gWeightBytes;
[[vk::binding(6, 0)]] ByteAddressBuffer                        gBiasBytes;
[[vk::binding(7, 0)]] RWStructuredBuffer<float4>               gOutRadiance;

[shader("compute")]
[numthreads(64, 1, 1)]
public void mainInlineEvalCoopVec(uint3 dtid : SV_DispatchThreadID) {
    uint idx = dtid.x;
    if (idx >= pc.sampleCount) {
        return;
    }

    NrcQuery q = gSamples[idx];
    CynnlActivationParams ap;
    ap.leakyAlpha = pc.leakyAlpha;
    ap.softplusBeta = pc.softplusBeta;
    ap.safeExpMaxLog = pc.safeExpMaxLog;
    bool opt = (pc.useOptimalLayout != 0u);

    float3 rad = float3(0.0, 0.0, 0.0);
    if (pc.hiddenWidth == 32u) {
        rad = cynrcEvalInlineCoopVec<32>(
            q.position, q.viewDir, q.normal, q.roughness,
            q.diffuseAlbedo, q.specularAlbedo,
            pc.space, pc.sliceCount, pc.paddedEncDim, pc.numLayers, opt,
            gSlices, gGridLevels, gEncParams, gCoopLayers, gWeightBytes, gBiasBytes, ap);
    } else if (pc.hiddenWidth == 64u) {
        rad = cynrcEvalInlineCoopVec<64>(
            q.position, q.viewDir, q.normal, q.roughness,
            q.diffuseAlbedo, q.specularAlbedo,
            pc.space, pc.sliceCount, pc.paddedEncDim, pc.numLayers, opt,
            gSlices, gGridLevels, gEncParams, gCoopLayers, gWeightBytes, gBiasBytes, ap);
    } else {
        rad = cynrcEvalInlineCoopVec<128>(
            q.position, q.viewDir, q.normal, q.roughness,
            q.diffuseAlbedo, q.specularAlbedo,
            pc.space, pc.sliceCount, pc.paddedEncDim, pc.numLayers, opt,
            gSlices, gGridLevels, gEncParams, gCoopLayers, gWeightBytes, gBiasBytes, ap);
    }

    gOutRadiance[idx] = float4(rad, 1.0);
}

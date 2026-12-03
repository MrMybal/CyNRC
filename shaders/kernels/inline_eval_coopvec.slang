// Copyright (c) 2026 CyNRC Contributors
// SPDX-License-Identifier: MIT
//
// Mode 2 (Inline Slang CoopVec) kernel invoking `cynrcEvalInlineCoopVec` from `import cynrc_coopvec;`.
// Bindings 1-7: CynnlInlineEvalDesc + the CyNNL network buffers in InlinePath::CoopVec order.

module inline_eval_coopvec;

import cynrc_coopvec;

struct InlineEvalCoopVecPC {
    NrcSpaceParams space; // 48 bytes
    uint  sampleCount;
    uint  pad0;
    uint  pad1;
    uint  pad2;
}; // 64 bytes

[[vk::push_constant]]
ConstantBuffer<InlineEvalCoopVecPC> pc;

[[vk::binding(0, 0)]] StructuredBuffer<NrcQuery>               gSamples;
[[vk::binding(1, 0)]] StructuredBuffer<CynnlInlineEvalDesc>    gDesc;
[[vk::binding(2, 0)]] StructuredBuffer<CynnlEncodingSliceDesc> gSlices;
[[vk::binding(3, 0)]] StructuredBuffer<CynnlGridLevelDesc>     gGridLevels;
[[vk::binding(4, 0)]] ByteAddressBuffer                        gEncParamsFp16;
[[vk::binding(5, 0)]] StructuredBuffer<CynnlCoopLayerMeta>     gCoopLayers;
[[vk::binding(6, 0)]] ByteAddressBuffer                        gCoopWeights;
[[vk::binding(7, 0)]] ByteAddressBuffer                        gCoopBiases;
[[vk::binding(8, 0)]] RWStructuredBuffer<float4>               gOutRadiance;

[shader("compute")]
[numthreads(64, 1, 1)]
public void mainInlineEvalCoopVec(uint3 dtid : SV_DispatchThreadID) {
    uint idx = dtid.x;
    if (idx >= pc.sampleCount) {
        return;
    }

    NrcQuery q = gSamples[idx];
    float3 rad = cynrcEvalInlineCoopVec(
        q.position, q.viewDir, q.normal, q.roughness,
        q.diffuseAlbedo, q.specularAlbedo,
        pc.space, gDesc[0],
        gSlices, gGridLevels, gEncParamsFp16, gCoopLayers, gCoopWeights, gCoopBiases);

    gOutRadiance[idx] = float4(rad, 1.0);
}

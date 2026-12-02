// Copyright (c) 2026 CyNRC Contributors
// SPDX-License-Identifier: MIT

module raster_gi_query;

import cynrc;

struct RasterGiQueryPC {
    NrcSpaceParams space; // 48 bytes
    float3 cameraPos;
    uint   fullWidth;

    uint   fullHeight;
    uint   lowWidth;
    uint   lowHeight;
    uint   resDivisor;    // 1 = Full, 2 = Half, 4 = Quarter
}; // 80 bytes

[[vk::push_constant]]
ConstantBuffer<RasterGiQueryPC> pc;

[[vk::binding(0, 0)]] StructuredBuffer<float4>  gPosRough;    // xyz = worldPos, w = roughness
[[vk::binding(1, 0)]] StructuredBuffer<float4>  gNormalValid; // xyz = normal,   w = valid (>0)
[[vk::binding(2, 0)]] StructuredBuffer<float4>  gDiffuseDepth;// xyz = kd,       w = linearDepth
[[vk::binding(3, 0)]] StructuredBuffer<float4>  gSpecular;    // xyz = ks,       w = unused
[[vk::binding(4, 0)]] RWStructuredBuffer<float> gPackedInputs;

[shader("compute")]
[numthreads(8, 8, 1)]
public void mainRasterGiQuery(uint3 dtid : SV_DispatchThreadID) {
    if (dtid.x >= pc.lowWidth || dtid.y >= pc.lowHeight) {
        return;
    }

    // Center-aligned sample in the divisor x divisor full-res footprint
    uint halfOff = pc.resDivisor >> 1u;
    uint fx = min(dtid.x * pc.resDivisor + halfOff, pc.fullWidth - 1u);
    uint fy = min(dtid.y * pc.resDivisor + halfOff, pc.fullHeight - 1u);
    uint fullIdx = fy * pc.fullWidth + fx;
    uint lowIdx  = dtid.y * pc.lowWidth + dtid.x;

    float4 nVal = gNormalValid[fullIdx];
    if (nVal.w <= 0.0) {
        uint base = lowIdx * CYNRC_INPUT_DIM;
        [unroll]
        for (uint i = 0u; i < CYNRC_INPUT_DIM; ++i) {
            gPackedInputs[base + i] = 0.0;
        }
        return;
    }

    float4 posR = gPosRough[fullIdx];
    float4 kdD  = gDiffuseDepth[fullIdx];
    float4 ksP  = gSpecular[fullIdx];
    float3 wo   = cynrcSafeNormalize(pc.cameraPos - posR.xyz);

    cynrcWritePackedInput(
        posR.xyz, wo, nVal.xyz, posR.w, kdD.xyz, ksP.xyz,
        pc.space, gPackedInputs, lowIdx);
}

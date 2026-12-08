// Copyright (c) 2026 CyNRC Contributors
// SPDX-License-Identifier: MIT
//
// Test kernel: a host shader that reaches CyNRC only through the NrcDeviceData block's device address
// (the pattern of Cyveyl's path hooks, PathHookContext::hostData). One source, two programs: FP16
// (cynrc) and CoopVec (cynrc_coopvec, CYNRC_COOPVEC=1), with the same call.
//   mode 0: evaluate every sample (cynrcEvalInline on NrcDeviceData::network)
//   mode 1: evaluate, then append the sample as a query and as a one-vertex training chain

import cynrc;
#if defined(CYNRC_COOPVEC)
import cynrc_coopvec;
#endif

struct DeviceDataEvalPC {
    uint64_t deviceData; // VkNrcSession::deviceDataAddress()
    uint sampleCount;
    uint mode;
};

[[vk::push_constant]]
ConstantBuffer<DeviceDataEvalPC> pc;

[[vk::binding(0, 0)]] StructuredBuffer<NrcQuery>   gSamples;
[[vk::binding(1, 0)]] RWStructuredBuffer<float4>   gOut;

[shader("compute")]
[numthreads(64, 1, 1)]
void mainDeviceDataEval(uint3 dtid : SV_DispatchThreadID) {
    uint idx = dtid.x;
    if (idx >= pc.sampleCount) {
        return;
    }
    NrcDeviceData d = cynrcLoadDeviceData(pc.deviceData);
    NrcQuery q = gSamples[idx];
    float3 rad = cynrcEvalInline(q.position, q.viewDir, q.normal, q.roughness, q.diffuseAlbedo,
                                 q.specularAlbedo, d.space, d.desc, d.network);
    gOut[idx] = float4(rad, 1.0);

    if (pc.mode == 1u) {
        cynrcAppendQueryAt(d, q);

        uint first = cynrcReserveTrainVerticesAt(d, 1u);
        if (first != CYNRC_INVALID_INDEX) {
            NrcTrainVertex v = (NrcTrainVertex)0;
            v.position = q.position;
            v.roughness = q.roughness;
            v.viewDir = q.viewDir;
            v.normal = q.normal;
            v.diffuseAlbedo = q.diffuseAlbedo;
            v.specularAlbedo = q.specularAlbedo;
            v.directRadiance = float3(0.25, 0.5, 0.75);
            v.flags = CYNRC_VERTEX_FLAG_VALID;
            cynrcWriteTrainVertexAt(d, first, v);
            NrcTrainRecord r = (NrcTrainRecord)0;
            r.vertexOffset = first;
            r.vertexCount = 1u;
            r.terminalVertex = CYNRC_INVALID_INDEX;
            cynrcAppendTrainRecordAt(d, r);
        }
    }
}

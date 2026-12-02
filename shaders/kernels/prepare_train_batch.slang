// Copyright (c) 2026 CyNRC Contributors
// SPDX-License-Identifier: MIT

module prepare_train_batch;

import cynrc;

struct PrepareTrainBatchPC {
    uint maxTrainSamples;
    uint batchSize;
    uint stepSeed;
    uint sequentialIfFits; // 1 = preserve exact order when total <= batchSize
};

[[vk::push_constant]]
ConstantBuffer<PrepareTrainBatchPC> pc;

[[vk::binding(0, 0)]] StructuredBuffer<uint>    gTotalCount;
[[vk::binding(1, 0)]] StructuredBuffer<float>   gSrcInputs;
[[vk::binding(2, 0)]] StructuredBuffer<float>   gSrcTargets;
[[vk::binding(3, 0)]] RWStructuredBuffer<float> gDstInputs;
[[vk::binding(4, 0)]] RWStructuredBuffer<float> gDstTargets;
[[vk::binding(5, 0)]] RWStructuredBuffer<uint>  gBatchCount;

[shader("compute")]
[numthreads(64, 1, 1)]
public void mainPrepareTrainBatch(uint3 dtid : SV_DispatchThreadID) {
    uint total = min(gTotalCount[0], pc.maxTrainSamples);
    uint batchCount = min(total, pc.batchSize);

    uint idx = dtid.x;
    if (idx == 0u) {
        gBatchCount[0] = batchCount;
    }
    if (idx >= batchCount || total == 0u) {
        return;
    }

    uint srcIdx = (pc.sequentialIfFits != 0u && total <= pc.batchSize)
        ? idx
        : (cynrcWangHash(idx ^ pc.stepSeed) % total);

    uint srcInBase = srcIdx * CYNRC_INPUT_DIM;
    uint dstInBase = idx * CYNRC_INPUT_DIM;
    [unroll]
    for (uint i = 0u; i < CYNRC_INPUT_DIM; ++i) {
        gDstInputs[dstInBase + i] = gSrcInputs[srcInBase + i];
    }

    uint srcTgtBase = srcIdx * CYNRC_OUTPUT_DIM;
    uint dstTgtBase = idx * CYNRC_OUTPUT_DIM;
    gDstTargets[dstTgtBase + 0u] = gSrcTargets[srcTgtBase + 0u];
    gDstTargets[dstTgtBase + 1u] = gSrcTargets[srcTgtBase + 1u];
    gDstTargets[dstTgtBase + 2u] = gSrcTargets[srcTgtBase + 2u];
}

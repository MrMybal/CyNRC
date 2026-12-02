// Copyright (c) 2026 CyNRC Contributors
// SPDX-License-Identifier: MIT
//
// Public inline Slang extension for VK_NV_cooperative_vector:
//   import cynrc;
//   import cynrc_coopvec;

module cynrc_coopvec;

__exported import cynrc;
__exported import cynnl_coopvec;

public float3 cynrcEvalInlineCoopVec<int HidN>(
    float3 position,
    float3 viewDir,
    float3 normal,
    float roughness,
    float3 diffuseAlbedo,
    float3 specularAlbedo,
    NrcSpaceParams space,
    uint sliceCount,
    uint paddedEncDim,
    uint numLayers,
    bool useOptimalLayout,
    StructuredBuffer<CynnlEncodingSliceDesc> gSlices,
    StructuredBuffer<CynnlGridLevelDesc> gGridLevels,
    StructuredBuffer<float> gEncParams,
    StructuredBuffer<CynnlCoopLayerMeta> gCoopLayers,
    ByteAddressBuffer gWeightBytes,
    ByteAddressBuffer gBiasBytes,
    CynnlActivationParams actParams)
{
    float inVec[CYNNL_MAX_HIDDEN];
    float packed[CYNRC_INPUT_DIM];
    cynrcPackInput(position, viewDir, normal, roughness, diffuseAlbedo, specularAlbedo, space, packed);
    [unroll]
    for (uint i = 0u; i < CYNRC_INPUT_DIM; ++i) {
        inVec[i] = packed[i];
    }

    float encBuf[CYNNL_MAX_HIDDEN];
    cynnlEncodeComposite(sliceCount, paddedEncDim, gSlices, gGridLevels, gEncParams, 0u, inVec, encBuf);

    CoopVec<half, 16> outV = cynnlMlpEvalCoopVec<HidN>(
        encBuf, paddedEncDim, numLayers,
        0u, 0u, 0u, useOptimalLayout,
        gCoopLayers, gWeightBytes, gBiasBytes, actParams);

    float3 pred = cynrcSanitizeAndClamp(float3(float(outV[0]), float(outV[1]), float(outV[2])), space.maxTrainRadiance);
    bool factorize = (space.radiometryFlags & CYNRC_SPACE_FLAG_FACTORIZE) != 0u;
    return cynrcRemodulateRadiance(pred, diffuseAlbedo, specularAlbedo, factorize);
}

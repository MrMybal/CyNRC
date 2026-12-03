// Copyright (c) 2026 CyNRC Contributors
// SPDX-License-Identifier: MIT
//
// Public inline Slang extension for VK_NV_cooperative_vector:
//   import cynrc;
//   import cynrc_coopvec;

module cynrc_coopvec;

__exported import cynrc;
__exported import cynnl_inline_eval_coopvec;
// CynnlCoopLayerMeta (in cynnlEvalInlineCoopVec's signature) lives in cynnl_coopvec, which
// cynnl_inline_eval_coopvec imports without re-exporting it (CyNNL 0.3.0).
__exported import cynnl_coopvec;

// CoopVec variant of cynrcEvalInlineFp16, built on cynnlEvalInlineCoopVec: bind the network buffers
// of VkNrcSession::inlineWeights(useEma) in the cynnl::vk::InlinePath::CoopVec order. Use it only
// when VkNrcSession::supportsInlineCoopVec() is true: the device has VK_NV_cooperative_vector, the
// configuration fits the CoopVec evaluator and the CoopVec weight buffers follow training
// (CYNNL_INLINE_FLAG_COOPVEC_LIVE). The weight layout (row-major or InferencingOptimal) comes from
// desc.coopVecOptimalLayout.
public float3 cynrcEvalInlineCoopVec(
    float3 position,
    float3 viewDir,
    float3 normal,
    float roughness,
    float3 diffuseAlbedo,
    float3 specularAlbedo,
    NrcSpaceParams space,
    CynnlInlineEvalDesc desc,
    StructuredBuffer<CynnlEncodingSliceDesc> gSlices,
    StructuredBuffer<CynnlGridLevelDesc> gGridLevels,
    ByteAddressBuffer gEncParamsFp16,
    StructuredBuffer<CynnlCoopLayerMeta> gCoopLayers,
    ByteAddressBuffer gCoopWeights,
    ByteAddressBuffer gCoopBiases)
{
    float inVec[CYNNL_MAX_HIDDEN];
    float packed[CYNRC_INPUT_DIM];
    cynrcPackInput(position, viewDir, normal, roughness, diffuseAlbedo, specularAlbedo, space, packed);
    [unroll]
    for (uint i = 0u; i < CYNRC_INPUT_DIM; ++i) {
        inVec[i] = packed[i];
    }

    float outVec[CYNNL_MAX_HIDDEN];
    cynnlEvalInlineCoopVec(desc, 0u, gSlices, gGridLevels, gEncParamsFp16, gCoopLayers, gCoopWeights,
                           gCoopBiases, inVec, outVec);

    float3 pred = cynrcSanitizeAndClamp(float3(outVec[0], outVec[1], outVec[2]), space.maxTrainRadiance);
    bool factorize = (space.radiometryFlags & CYNRC_SPACE_FLAG_FACTORIZE) != 0u;
    return cynrcRemodulateRadiance(pred, diffuseAlbedo, specularAlbedo, space.demodEpsilon, factorize);
}

// Copyright (c) 2026 CyNRC Contributors
// SPDX-License-Identifier: MIT

#include <doctest/doctest.h>

#include "cynrc/core/config.hpp"
#include "cynrc/core/cpu_session.hpp"
#include "cynrc/core/math.hpp"

#include <array>
#include <cmath>
#include <limits>

using namespace cynrc;

TEST_CASE("Presets: Ultra, Balanced, Lite validate and fit W64 CoopMat budget") {
    for (NrcPreset preset : {NrcPreset::Ultra, NrcPreset::Balanced, NrcPreset::Lite}) {
        NrcConfig cfg = NrcConfig::makePreset(preset, {-2.0f, -1.0f, -3.0f}, {2.0f, 3.0f, 1.0f});
        REQUIRE(validateNrcConfig(cfg).ok());

        const auto netCfg = buildCynnlNetworkConfig(cfg);
        const uint32_t encDim = cynnl::computeEncodingOutputDim(netCfg.encoding);
        CHECK(encDim <= 64u);
        CHECK(encDim % 16u == 0u);
        CHECK(netCfg.encoding.inputDim == kNrcInputDim);
        CHECK(netCfg.mlp.outputDim == kNrcOutputDim);

        auto sess = CpuNrcSession::create(cfg);
        REQUIRE(sess.ok());
        CHECK(sess.value().network().inputDim() == kNrcInputDim);
        CHECK(sess.value().network().outputDim() == kNrcOutputDim);
    }

    // Lite HashGrid3D 8L option
    NrcConfig liteHg = NrcConfig::makePreset(NrcPreset::Lite);
    liteHg.liteUseHashGrid = true;
    REQUIRE(validateNrcConfig(liteHg).ok());
    const auto liteNet = buildCynnlNetworkConfig(liteHg);
    CHECK(cynnl::computeEncodingOutputDim(liteNet.encoding) == 32u);
    CHECK(CpuNrcSession::create(liteHg).ok());

    // Both spread constants are validated
    NrcConfig badTrainC = NrcConfig::makePreset(NrcPreset::Lite);
    badTrainC.trainSpreadTerminationC = -1.0f;
    CHECK_FALSE(validateNrcConfig(badTrainC).ok());
    badTrainC.trainSpreadTerminationC = std::numeric_limits<float>::quiet_NaN();
    CHECK_FALSE(validateNrcConfig(badTrainC).ok());
}

TEST_CASE("Space Normalization: AABB linear, spherical contraction, and log contraction") {
    NrcConfig cfg = NrcConfig::makePreset(NrcPreset::Lite, {-2.0f, 0.0f, -4.0f}, {2.0f, 4.0f, 4.0f});

    SUBCASE("AABB Linear") {
        cfg.spaceMapping = SpaceMappingMode::AabbLinear;
        const auto sp = cfg.toSpaceParams();

        const Vec3 pMin = normalizeScenePosition({-2.0f, 0.0f, -4.0f}, sp);
        const Vec3 pMid = normalizeScenePosition({ 0.0f, 2.0f,  0.0f}, sp);
        const Vec3 pMax = normalizeScenePosition({ 2.0f, 4.0f,  4.0f}, sp);
        const Vec3 pOut = normalizeScenePosition({50.0f, -99.0f, 100.0f}, sp);

        CHECK(pMin.x == doctest::Approx(0.0f));
        CHECK(pMin.y == doctest::Approx(0.0f));
        CHECK(pMin.z == doctest::Approx(0.0f));

        CHECK(pMid.x == doctest::Approx(0.5f));
        CHECK(pMid.y == doctest::Approx(0.5f));
        CHECK(pMid.z == doctest::Approx(0.5f));

        CHECK(pMax.x == doctest::Approx(1.0f));
        CHECK(pMax.y == doctest::Approx(1.0f));
        CHECK(pMax.z == doctest::Approx(1.0f));

        CHECK(pOut.x == doctest::Approx(1.0f));
        CHECK(pOut.y == doctest::Approx(0.0f));
        CHECK(pOut.z == doctest::Approx(1.0f));
    }

    SUBCASE("Spherical Contraction (unbounded scenes)") {
        cfg.spaceMapping = SpaceMappingMode::SphericalContraction;
        const auto sp = cfg.toSpaceParams();

        const Vec3 pCenter = normalizeScenePosition({0.0f, 2.0f, 0.0f}, sp);
        CHECK(pCenter.x == doctest::Approx(0.5f));
        CHECK(pCenter.y == doctest::Approx(0.5f));
        CHECK(pCenter.z == doctest::Approx(0.5f));

        // Continuity across unit sphere r = 1 along +X (x = 2.0 -> u = (1, 0, 0))
        const Vec3 pInner = normalizeScenePosition({1.999f, 2.0f, 0.0f}, sp);
        const Vec3 pOuter = normalizeScenePosition({2.001f, 2.0f, 0.0f}, sp);
        CHECK(std::fabs(pOuter.x - pInner.x) < 1e-3f);

        // Far field remains strictly inside [0, 1]^3 and strictly monotonic
        const Vec3 pMidFar = normalizeScenePosition({20.0f, 2.0f, 0.0f}, sp);
        const Vec3 pVeryFar = normalizeScenePosition({100000.0f, 2.0f, 0.0f}, sp);
        CHECK(pMidFar.x > pOuter.x);
        CHECK(pVeryFar.x > pMidFar.x);
        CHECK(pVeryFar.x <= 1.0f);
        CHECK(pVeryFar.x == doctest::Approx(1.0f).epsilon(1e-3));
    }

    SUBCASE("Logarithmic Contraction (unbounded scenes)") {
        cfg.spaceMapping = SpaceMappingMode::LogContraction;
        const auto sp = cfg.toSpaceParams();

        const Vec3 pCenter = normalizeScenePosition({0.0f, 2.0f, 0.0f}, sp);
        CHECK(pCenter.x == doctest::Approx(0.5f));
        CHECK(pCenter.y == doctest::Approx(0.5f));
        CHECK(pCenter.z == doctest::Approx(0.5f));

        const Vec3 pNear = normalizeScenePosition({2.0f, 2.0f, 0.0f}, sp);
        const Vec3 pFar = normalizeScenePosition({500.0f, 2.0f, 0.0f}, sp);
        const Vec3 pNegFar = normalizeScenePosition({-500.0f, 2.0f, 0.0f}, sp);
        CHECK(pNear.x > 0.5f);
        CHECK(pFar.x > pNear.x);
        CHECK(pFar.x < 1.0f);
        CHECK(pNegFar.x > 0.0f);
        CHECK(pNegFar.x == doctest::Approx(1.0f - pFar.x).epsilon(1e-5));
    }
}

TEST_CASE("Area / Spread Path Termination Heuristic") {
    const float a0 = computePrimarySpread(/*hitDist=*/2.5f, /*absCosTheta0=*/1.0f);
    CHECK(a0 > 0.0f);

    // 1. Typical diffuse bounce (pdf ~ 1/pi, d = 0.8) terminates with c = 0.01
    const float diffSpread = updatePathSpread(0.0f, /*segDist=*/0.8f, /*pdf=*/kInvPi, /*cos=*/0.7f);
    CHECK(shouldTerminatePath(diffSpread, a0, 0.01f));

    // 2. Very tight corner diffuse bounce (d = 0.02) does NOT terminate yet (preserves contact shadows)
    const float cornerSpread = updatePathSpread(0.0f, /*segDist=*/0.02f, /*pdf=*/kInvPi, /*cos=*/0.8f);
    CHECK_FALSE(shouldTerminatePath(cornerSpread, a0, 0.01f));

    // 3. Sharp glossy / mirror bounce (pdf = 5000, d = 1.0) does NOT terminate
    const float specSpread = updatePathSpread(0.0f, /*segDist=*/1.0f, /*pdf=*/5000.0f, /*cos=*/0.9f);
    CHECK_FALSE(shouldTerminatePath(specSpread, a0, 0.01f));

    // 4. Subsequent diffuse bounce after mirror DOES accumulate spread and terminate
    const float afterSpecDiff = updatePathSpread(specSpread, /*segDist=*/0.8f, /*pdf=*/kInvPi, /*cos=*/0.7f);
    CHECK(shouldTerminatePath(afterSpecDiff, a0, 0.01f));
}

TEST_CASE("Reflectance Factorization: Albedo Demodulation, Remodulation & Sanitization") {
    const Vec3 incident{0.6f, 0.4f, 0.25f};
    const Vec3 whiteKd{0.85f, 0.85f, 0.85f};
    const Vec3 blackKd{0.08f, 0.08f, 0.08f};
    const Vec3 zeroKs{0.0f, 0.0f, 0.0f};

    // Scattered radiance on checkerboard bright vs dark squares
    const Vec3 scatWhite = incident * whiteKd;
    const Vec3 scatBlack = incident * blackKd;

    const Vec3 demodWhite = demodulateRadiance(scatWhite, whiteKd, zeroKs, 1e-4f, true);
    const Vec3 demodBlack = demodulateRadiance(scatBlack, blackKd, zeroKs, 1e-4f, true);

    // Both squares produce nearly identical smooth demodulated radiance
    CHECK(demodWhite.x == doctest::Approx(incident.x).epsilon(2e-3));
    CHECK(demodBlack.x == doctest::Approx(incident.x).epsilon(2e-3));
    CHECK(std::fabs(demodWhite.x - demodBlack.x) < 2e-3f);

    // Remodulation restores sharp high-contrast albedo
    const Vec3 recWhite = remodulateRadiance(demodWhite, whiteKd, zeroKs, 1e-4f, true);
    const Vec3 recBlack = remodulateRadiance(demodBlack, blackKd, zeroKs, 1e-4f, true);
    CHECK(recWhite.x == doctest::Approx(scatWhite.x).epsilon(2e-3));
    CHECK(recBlack.x == doctest::Approx(scatBlack.x).epsilon(2e-3));

    // Remodulation is the exact inverse of demodulation for any epsilon (regression: it multiplied by r
    // instead of r + eps, darkening dark albedos by r / (r + eps), ~11% at r = 0.08 and eps = 1e-2).
    for (float eps : {1e-2f, 5e-2f}) {
        const Vec3 d = demodulateRadiance(scatBlack, blackKd, zeroKs, eps, true);
        const Vec3 rec = remodulateRadiance(d, blackKd, zeroKs, eps, true);
        CHECK(rec.x == doctest::Approx(scatBlack.x).epsilon(1e-5));
        CHECK(rec.z == doctest::Approx(scatBlack.z).epsilon(1e-5));
    }
    // A channel without reflectance stays black.
    const Vec3 noRed = remodulateRadiance({1.0f, 1.0f, 1.0f}, {0.0f, 0.5f, 0.5f}, zeroKs, 1e-2f, true);
    CHECK(noRed.x == 0.0f);
    CHECK(noRed.y == doctest::Approx(0.51f));

    // Disabled factorization is pass-through (with >= 0 clamp on remod)
    const Vec3 passthrough = demodulateRadiance(scatWhite, whiteKd, zeroKs, 1e-2f, false);
    CHECK(passthrough.x == doctest::Approx(scatWhite.x));
    const Vec3 negClamp = remodulateRadiance({-0.5f, 0.3f, 1.0f}, whiteKd, zeroKs, 1e-2f, true);
    CHECK(negClamp.x == 0.0f);
    CHECK(negClamp.y == doctest::Approx(0.3f * (0.85f + 1e-2f)));

    // NaN / Inf / firefly sanitization
    const float nanVal = std::numeric_limits<float>::quiet_NaN();
    const float infVal = std::numeric_limits<float>::infinity();
    const Vec3 clean = sanitizeAndClampRadiance({nanVal, infVal, 5000.0f}, 100.0f);
    CHECK(clean.x == 0.0f);
    CHECK(clean.y == 0.0f);
    CHECK(clean.z == 100.0f);
}

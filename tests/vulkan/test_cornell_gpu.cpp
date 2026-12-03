// Copyright (c) 2026 CyNRC Contributors
// SPDX-License-Identifier: MIT

#include <doctest/doctest.h>

#include "cynrc/vk/cornell_renderer.hpp"
#include "vk_test_harness.hpp"

#include <algorithm>
#include <cmath>
#include <iomanip>
#include <iostream>
#include <vector>

using namespace cynrc;
using namespace cynrc::vk;
using namespace cynrc::vk::test;

TEST_CASE("Cornell Box GPU (256x256): GT vs 1-bounce vs PT+CyNRC (Frames 1,5,15,30) + Dynamic Light + EMA Stability") {
    auto& h = VkTestHarness::shared();
    REQUIRE_MESSAGE(h.ok(), h.initError());

    constexpr uint32_t kW = 256u;
    constexpr uint32_t kH = 256u;

    auto renRes = VkCornellRenderer::create(h.ctx(), kW, kH);
    REQUIRE(renRes.ok());
    auto& ren = renRes.value();

    CornellSceneParams sceneA{}; // Warm centered ceiling light
    CornellSceneParams sceneB{}; // Dynamic light jump at frame 30: shifted + cool cyan/blue
    sceneB.light.center = {0.38f, 0.998f, 0.25f};
    sceneB.light.emission = {2.0f, 10.5f, 18.0f};

    // 1. Ground Truth 8-bounce (256 SPP) & 1-bounce baseline (256 SPP) on Scene A
    auto gtARes = ren.renderReference(h.queue(), h.commandPool(), sceneA, /*spp=*/256u, /*maxBounces=*/8u);
    REQUIRE(gtARes.ok());
    const auto& gtA = gtARes.value();

    auto oneBounceRes = ren.renderReference(h.queue(), h.commandPool(), sceneA, /*spp=*/256u, /*maxBounces=*/1u);
    REQUIRE(oneBounceRes.ok());
    const auto& oneBounce = oneBounceRes.value();
    const auto oneBounceM = computeImageMetrics(oneBounce, gtA, 1e-2f, 1.0f);

    // Ground Truth 8-bounce (256 SPP) on Scene B (after dynamic light jump)
    auto gtBRes = ren.renderReference(h.queue(), h.commandPool(), sceneB, /*spp=*/256u, /*maxBounces=*/8u);
    REQUIRE(gtBRes.ok());
    const auto& gtB = gtBRes.value();

    // 2. Create Balanced CyNRC session on GPU
    NrcConfig cfg = NrcConfig::makePreset(NrcPreset::Balanced, {-1.05f, -1.05f, -1.05f}, {1.05f, 1.05f, 1.05f});
    cfg.learningRate = 1.0e-2f;
    cfg.encodingLearningRate = 2.0e-2f;
    cfg.emaDecay = 0.94f;
    cfg.trainBatchSize = 16384u;
    cfg.trainStepsPerFrame = 2u;
    cfg.maxSuffixBounces = 4u;

    VkNrcCreateInfo vci{};
    vci.config = cfg;
    vci.maxQueries = kW * kH;
    vci.maxTrainRecords = 16384u;
    vci.maxTrainVertices = 65536u;
    vci.maxRasterWidth = kW;
    vci.maxRasterHeight = kH;
    auto sessRes = VkNrcSession::create(h.ctx(), vci);
    REQUIRE(sessRes.ok());
    auto& sess = sessRes.value();
    REQUIRE(sess.resetCache(h.queue(), h.commandPool(), 42ull).ok());

    std::cout << std::fixed << std::setprecision(4);
    std::cout << "[Cornell GPU 256x256] 1-Bounce vs GT: MSE=" << oneBounceM.mse
              << " RelMSE=" << oneBounceM.relativeMse << " PSNR=" << oneBounceM.psnrDb << " dB\n";

    CornellImageMetrics mF1{}, mF5{}, mF15{}, mF30{};
    for (uint32_t f = 1u; f <= 30u; ++f) {
        auto tr = ren.runNrcFrame(h.queue(), h.commandPool(), sceneA, sess, f,
                                  /*spp=*/1u, /*trainPixelStride=*/16u, /*runTraining=*/true,
                                  /*useEma=*/true, /*forceFirstBounce=*/false, /*readback=*/false);
        REQUIRE(tr.ok());

        if (f == 1u || f == 5u || f == 15u || f == 30u) {
            auto ev = ren.runNrcFrame(h.queue(), h.commandPool(), sceneA, sess, 10000u + f,
                                      /*spp=*/16u, /*trainPixelStride=*/16u, /*runTraining=*/false,
                                      /*useEma=*/true, /*forceFirstBounce=*/false, /*readback=*/true);
            REQUIRE(ev.ok());
            const auto m = computeImageMetrics(ev.value(), gtA, 1e-2f, 1.0f);
            CHECK(m.nanOrInfCount == 0u);
            std::cout << "[Cornell GPU 256x256] PT+CyNRC Frame " << std::setw(2) << f
                      << ": MSE=" << m.mse << " RelMSE=" << m.relativeMse
                      << " PSNR=" << m.psnrDb << " dB\n";
            if (f == 1u) mF1 = m;
            if (f == 5u) mF5 = m;
            if (f == 15u) mF15 = m;
            if (f == 30u) mF30 = m;
        }
    }

    // Verify convergence from frame 1 -> frame 30 and large improvement over 1-bounce
    CHECK(mF30.psnrDb > mF1.psnrDb + 1.5);
    CHECK(mF30.relativeMse < mF1.relativeMse * 0.60);
    CHECK(mF30.mse < oneBounceM.mse * 0.15);
    CHECK(mF30.relativeMse < oneBounceM.relativeMse * 0.20);
    CHECK(mF30.psnrDb > oneBounceM.psnrDb + 8.0);

    // 3. Temporal stability: EMA ON vs EMA OFF across 6 consecutive online training frames (fixed seed for eval)
    double emaFlickerSum = 0.0;
    double rawFlickerSum = 0.0;
    std::vector<Vec3> prevEma, prevRaw;
    for (uint32_t k = 0u; k < 6u; ++k) {
        // One online training frame (new stochastic samples -> jitter in raw weights, smooth in EMA weights)
        REQUIRE(ren.runNrcFrame(h.queue(), h.commandPool(), sceneA, sess, 200u + k,
                                1u, 16u, true, true, false, false).ok());

        // Query identical G-Buffer surfaces with EMA ON vs EMA OFF to measure pure weight-jitter flicker
        auto curEma = ren.renderRasterGi(h.queue(), h.commandPool(), sceneA, sess,
                                         RasterGiResolution::Full, /*useEma=*/true, /*addDirect=*/false);
        auto curRaw = ren.renderRasterGi(h.queue(), h.commandPool(), sceneA, sess,
                                         RasterGiResolution::Full, /*useEma=*/false, /*addDirect=*/false);
        REQUIRE(curEma.ok());
        REQUIRE(curRaw.ok());
        if (k > 0u) {
            emaFlickerSum += computeImageMetrics(curEma.value(), prevEma).mse;
            rawFlickerSum += computeImageMetrics(curRaw.value(), prevRaw).mse;
        }
        prevEma = std::move(curEma.value());
        prevRaw = std::move(curRaw.value());
    }
    std::cout << "[Cornell GPU Stability] Temporal jitter MSE: EMA ON=" << (emaFlickerSum / 5.0)
              << " vs EMA OFF=" << (rawFlickerSum / 5.0) << "\n";
    CHECK(emaFlickerSum < rawFlickerSum * 0.5);

    // 4. Dynamic Light Jump at Frame 30 -> Scene B (frames 31..45)
    CornellImageMetrics mD31{}, mD35{}, mD45{};
    for (uint32_t f = 31u; f <= 45u; ++f) {
        REQUIRE(ren.runNrcFrame(h.queue(), h.commandPool(), sceneB, sess, f,
                                1u, 16u, true, true, false, false).ok());

        if (f == 31u || f == 35u || f == 45u) {
            auto ev = ren.runNrcFrame(h.queue(), h.commandPool(), sceneB, sess, 20000u + f,
                                      16u, 16u, false, true, false, true);
            REQUIRE(ev.ok());
            const auto m = computeImageMetrics(ev.value(), gtB, 1e-2f, 1.0f);
            CHECK(m.nanOrInfCount == 0u);
            std::cout << "[Cornell GPU Dynamic] Frame " << f
                      << " vs GT_B: MSE=" << m.mse << " RelMSE=" << m.relativeMse
                      << " PSNR=" << m.psnrDb << " dB\n";
            if (f == 31u) mD31 = m;
            if (f == 35u) mD35 = m;
            if (f == 45u) mD45 = m;
        }
    }

    CHECK(mD45.mse < mD31.mse * 0.35);
    CHECK(mD45.psnrDb > mD31.psnrDb + 4.5);
}

TEST_CASE("Cornell Box GPU Albedo Demodulation: sharp checkerboard wall WITH vs WITHOUT reflectance factorization") {
    auto& h = VkTestHarness::shared();
    REQUIRE_MESSAGE(h.ok(), h.initError());

    constexpr uint32_t kW = 256u;
    constexpr uint32_t kH = 256u;

    auto ren = VkCornellRenderer::create(h.ctx(), kW, kH).value();
    CornellSceneParams scene{};
    scene.checkerboardCells = 20u; // High-frequency micro-checkerboard texture

    // Exact center-primary Ground Truth (matches G-Buffer primary hits without subpixel AA edge bias)
    auto gtCenter = ren.renderReference(h.queue(), h.commandPool(), scene, 256u, 8u,
                                        /*indirectOnly=*/false, /*centerPrimary=*/true).value();

    auto evalDemodMode = [&](bool enableFactorize, RasterGiResolution resMode) -> CornellImageMetrics {
        NrcConfig cfg = NrcConfig::makePreset(NrcPreset::Balanced, {-1.05f, -1.05f, -1.05f}, {1.05f, 1.05f, 1.05f});
        cfg.enableReflectanceFactorization = enableFactorize;
        cfg.learningRate = 1.0e-2f;
        cfg.encodingLearningRate = 2.0e-2f;
        cfg.emaDecay = 0.92f;
        cfg.trainBatchSize = 16384u;
        cfg.trainStepsPerFrame = 2u;

        VkNrcCreateInfo vci{};
        vci.config = cfg;
        vci.maxQueries = kW * kH;
        vci.maxTrainRecords = 16384u;
        vci.maxTrainVertices = 65536u;
        vci.maxRasterWidth = kW;
        vci.maxRasterHeight = kH;
        auto sess = VkNrcSession::create(h.ctx(), vci).value();
        REQUIRE(sess.resetCache(h.queue(), h.commandPool(), 77ull).ok());

        for (uint32_t f = 1u; f <= 20u; ++f) {
            REQUIRE(ren.runNrcFrame(h.queue(), h.commandPool(), scene, sess, f,
                                    1u, 16u, true, true, false, false).ok());
        }

        auto queried = ren.renderRasterGi(h.queue(), h.commandPool(), scene, sess,
                                          resMode, /*useEma=*/true, /*addDirect=*/false).value();
        return computeRegionMetrics(queried, gtCenter, kW, kH, kW / 2u, kH / 5u, (3u * kW) / 4u, kH / 2u, 1e-2f, 1.0f);
    };

    const auto withDemodFull = evalDemodMode(true, RasterGiResolution::Full);
    const auto withoutDemodFull = evalDemodMode(false, RasterGiResolution::Full);
    const auto withDemodQuarter = evalDemodMode(true, RasterGiResolution::Quarter);
    const auto withoutDemodQuarter = evalDemodMode(false, RasterGiResolution::Quarter);

    std::cout << "[Cornell GPU Checkerboard Full]    WITH demod: MSE=" << withDemodFull.mse << " PSNR=" << withDemodFull.psnrDb
              << " dB | WITHOUT demod: MSE=" << withoutDemodFull.mse << " PSNR=" << withoutDemodFull.psnrDb << " dB\n";
    std::cout << "[Cornell GPU Checkerboard Quarter] WITH demod: MSE=" << withDemodQuarter.mse << " PSNR=" << withDemodQuarter.psnrDb
              << " dB | WITHOUT demod: MSE=" << withoutDemodQuarter.mse << " PSNR=" << withoutDemodQuarter.psnrDb << " dB\n";

    CHECK(withDemodFull.nanOrInfCount == 0u);
    CHECK(withDemodFull.mse < withoutDemodFull.mse * 0.80);
    CHECK(withDemodFull.psnrDb > withoutDemodFull.psnrDb + 1.0);
    CHECK(withDemodQuarter.mse < withoutDemodQuarter.mse * 0.25);
    CHECK(withDemodQuarter.psnrDb > withoutDemodQuarter.psnrDb + 6.0);
}

TEST_CASE("Cornell Box GPU Mode 3 Raster GI: Full-res & Quarter-res + Bilateral Upsample vs GT Indirect GI") {
    auto& h = VkTestHarness::shared();
    REQUIRE_MESSAGE(h.ok(), h.initError());

    constexpr uint32_t kW = 256u;
    constexpr uint32_t kH = 256u;

    auto ren = VkCornellRenderer::create(h.ctx(), kW, kH).value();
    CornellSceneParams scene{};

    // Ground Truth pure indirect GI (8 bounces, bounce 0 direct excluded, center-aligned to G-Buffer)
    auto gtIndirect = ren.renderReference(h.queue(), h.commandPool(), scene, 256u, 8u,
                                          /*indirectOnly=*/true, /*centerPrimary=*/true).value();

    std::vector<Vec3> zeroGi(kW * kH, Vec3(0.0f));
    const auto zeroBaselineM = computeImageMetrics(zeroGi, gtIndirect, 1e-2f, 1.0f);

    // Dedicated Indirect-Only CyNRC session for Mode 3 Raster GI
    NrcConfig cfg = NrcConfig::makePreset(NrcPreset::Balanced, {-1.05f, -1.05f, -1.05f}, {1.05f, 1.05f, 1.05f});
    cfg.cacheIndirectOnly = true;
    cfg.learningRate = 1.0e-2f;
    cfg.encodingLearningRate = 2.0e-2f;
    cfg.emaDecay = 0.92f;
    cfg.trainBatchSize = 16384u;
    cfg.trainStepsPerFrame = 2u;

    VkNrcCreateInfo vci{};
    vci.config = cfg;
    vci.maxQueries = kW * kH;
    vci.maxTrainRecords = 16384u;
    vci.maxTrainVertices = 65536u;
    vci.maxRasterWidth = kW;
    vci.maxRasterHeight = kH;
    auto sess = VkNrcSession::create(h.ctx(), vci).value();
    REQUIRE(sess.resetCache(h.queue(), h.commandPool(), 321ull).ok());

    // Train online for 25 frames using path tracer suffixes
    for (uint32_t f = 1u; f <= 25u; ++f) {
        REQUIRE(ren.runNrcFrame(h.queue(), h.commandPool(), scene, sess, f,
                                1u, 16u, true, true, false, false).ok());
    }

    auto giFull = ren.renderRasterGi(h.queue(), h.commandPool(), scene, sess,
                                     RasterGiResolution::Full, /*useEma=*/true, /*addDirect=*/false).value();
    auto giQuarter = ren.renderRasterGi(h.queue(), h.commandPool(), scene, sess,
                                        RasterGiResolution::Quarter, /*useEma=*/true, /*addDirect=*/false).value();

    const auto fullM = computeImageMetrics(giFull, gtIndirect, 1e-2f, 1.0f);
    const auto quarterM = computeImageMetrics(giQuarter, gtIndirect, 1e-2f, 1.0f);

    std::cout << "[Cornell GPU Raster GI] Zero-GI baseline MSE=" << zeroBaselineM.mse << " PSNR=" << zeroBaselineM.psnrDb << " dB\n"
              << "[Cornell GPU Raster GI] Full-res GI:     MSE=" << fullM.mse << " PSNR=" << fullM.psnrDb << " dB\n"
              << "[Cornell GPU Raster GI] Quarter+Bilat:   MSE=" << quarterM.mse << " PSNR=" << quarterM.psnrDb << " dB\n";

    CHECK(fullM.nanOrInfCount == 0u);
    CHECK(quarterM.nanOrInfCount == 0u);
    CHECK(fullM.mse < zeroBaselineM.mse * 0.10);
    CHECK(quarterM.mse < zeroBaselineM.mse * 0.15);
    CHECK(fullM.psnrDb > 28.0);
    CHECK(quarterM.psnrDb > 26.0);
}

TEST_CASE("Cornell Box GPU training chains: contiguous suffixes, lit terminals, suffix limit") {
    // Regression: when the suffix filled up before the render path queried the cache, the terminal
    // vertex was recorded bounces later, detached from the chain (pc.maxRenderBounces is 2 in the
    // renderer, so a 1-vertex suffix with spread termination disabled exercises it).
    auto& h = VkTestHarness::shared();
    REQUIRE_MESSAGE(h.ok(), h.initError());

    constexpr uint32_t kW = 64u;
    constexpr uint32_t kH = 64u;
    auto ren = VkCornellRenderer::create(h.ctx(), kW, kH).value();
    CornellSceneParams scene{};

    NrcConfig cfg = NrcConfig::makePreset(NrcPreset::Lite, {-1.05f, -1.05f, -1.05f}, {1.05f, 1.05f, 1.05f});
    cfg.cacheIndirectOnly = true;
    cfg.maxSuffixBounces = 1u;
    cfg.spreadTerminationC = 1.0e6f;

    VkNrcCreateInfo vci{};
    vci.config = cfg;
    vci.maxQueries = kW * kH;
    vci.maxTrainRecords = 4096u;
    vci.maxTrainVertices = 16384u;
    vci.maxRasterWidth = kW;
    vci.maxRasterHeight = kH;
    auto sess = VkNrcSession::create(h.ctx(), vci).value();

    auto st = h.recordAndSubmit([&](VkCommandBuffer cmd) {
        sess.recordBeginFrame(cmd);
        return ren.recordPathTraceNrc(cmd, scene, sess, 1u, 1u, /*trainPixelStride=*/3u,
                                      /*runTraining=*/true, /*forceFirstBounce=*/false, /*resetAccum=*/true);
    });
    REQUIRE_MESSAGE(st.ok(), st.message);

    const uint32_t recCount = h.readFromDeviceBuffer<uint32_t>(sess.trainRecordCountBuffer(), 1u).at(0);
    const uint32_t vtxCount = h.readFromDeviceBuffer<uint32_t>(sess.trainVertexCountBuffer(), 1u).at(0);
    REQUIRE(recCount > 100u);
    const auto records = h.readFromDeviceBuffer<NrcTrainRecord>(sess.trainRecordBuffer(), recCount);
    const auto vertices = h.readFromDeviceBuffer<NrcTrainVertex>(sess.trainVertexBuffer(), vtxCount);

    uint32_t links = 0u, contiguous = 0u, terminals = 0u, lit = 0u;
    for (const auto& r : records) {
        if (r.terminalVertex == kInvalidIndex) continue;
        const auto& last = vertices[r.vertexOffset + r.vertexCount - 1u];
        const auto& tv = vertices[r.terminalVertex];
        ++links;
        if (dot(normalize(Vec3(last.position) - Vec3(tv.position)), Vec3(tv.viewDir)) > 0.98f) ++contiguous;
        ++terminals;
        if (std::max({tv.directRadiance[0], tv.directRadiance[1], tv.directRadiance[2]}) > 0.0f) ++lit;
    }
    INFO("links=" << links << " contiguous=" << contiguous << " lit=" << lit);
    REQUIRE(terminals > 100u);
    CHECK(static_cast<double>(contiguous) >= 0.99 * static_cast<double>(links));
    CHECK(static_cast<double>(lit) >= 0.2 * static_cast<double>(terminals));

    // A suffix longer than the GPU tracer stores is refused instead of being silently shortened.
    NrcConfig longCfg = cfg;
    longCfg.maxSuffixBounces = kCornellGpuMaxSuffixBounces + 1u;
    VkNrcCreateInfo longVci = vci;
    longVci.config = longCfg;
    auto longSess = VkNrcSession::create(h.ctx(), longVci).value();
    auto refused = h.recordAndSubmit([&](VkCommandBuffer cmd) {
        return ren.recordPathTraceNrc(cmd, scene, longSess, 1u);
    });
    CHECK_FALSE(refused.ok());
}

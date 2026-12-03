// Copyright (c) 2026 CyNRC Contributors
// SPDX-License-Identifier: MIT

#include <doctest/doctest.h>

#include "cynrc/core/cornell_scene.hpp"

#include "cynnl/core/thread_pool.hpp"

#include <algorithm>
#include <cmath>
#include <vector>

using namespace cynrc;

namespace {

// Chain links of the traced training data: suffix vertex i -> i+1 and last suffix vertex -> terminal.
// A link is contiguous when the later vertex's view direction points back at the earlier vertex.
struct ChainCheck {
    uint32_t links = 0u;
    uint32_t contiguous = 0u;
    uint32_t terminals = 0u;
    uint32_t litTerminals = 0u;
};

ChainCheck checkTrainingChains(const std::vector<NrcTrainRecord>& records,
                               const std::vector<NrcTrainVertex>& vertices) {
    ChainCheck c{};
    auto link = [&](const NrcTrainVertex& a, const NrcTrainVertex& b) {
        const Vec3 back = normalize(Vec3(a.position) - Vec3(b.position));
        ++c.links;
        if (dot(back, Vec3(b.viewDir)) > 0.98f) {
            ++c.contiguous;
        }
    };
    for (const auto& r : records) {
        for (uint32_t k = 0u; k + 1u < r.vertexCount; ++k) {
            link(vertices[r.vertexOffset + k], vertices[r.vertexOffset + k + 1u]);
        }
        if (r.terminalVertex != kInvalidIndex) {
            const auto& tv = vertices[r.terminalVertex];
            link(vertices[r.vertexOffset + r.vertexCount - 1u], tv);
            ++c.terminals;
            if (std::max({tv.directRadiance[0], tv.directRadiance[1], tv.directRadiance[2]}) > 0.0f) {
                ++c.litTerminals;
            }
        }
    }
    return c;
}

} // namespace

TEST_CASE("Cornell Box CPU End-to-End (64x64): PT + CyNRC captures multi-bounce color bleeding vs 1-bounce") {
    constexpr uint32_t kW = 64u;
    constexpr uint32_t kH = 64u;

    CornellSceneParams scene{};

    // 1. Ground Truth: 8 bounces, 64 SPP
    CornellRenderConfig gtCfg{};
    gtCfg.width = kW;
    gtCfg.height = kH;
    gtCfg.samplesPerPixel = 64u;
    gtCfg.maxBounces = 8u;
    gtCfg.frameSeed = 100ull;
    const std::vector<Vec3> gtImg = renderCornellReferenceCpu(scene, gtCfg);

    // 2. 1-bounce Direct-Only baseline: 64 SPP
    CornellRenderConfig directCfg = gtCfg;
    directCfg.maxBounces = 1u;
    const std::vector<Vec3> oneBounceImg = renderCornellReferenceCpu(scene, directCfg);

    const auto oneBounceMetrics = computeImageMetrics(oneBounceImg, gtImg, 1e-2f, 1.0f);

    // 3. PT + CyNRC online self-training (24 frames @ 1 SPP training, then evaluate @ 24 SPP)
    NrcConfig nrcCfg = NrcConfig::makePreset(NrcPreset::Lite, {-1.05f, -1.05f, -1.05f}, {1.05f, 1.05f, 1.05f});
    nrcCfg.liteUseHashGrid = true; // HashGrid3D 8L x 2F -> fast & spatially sharp on CPU
    nrcCfg.learningRate = 1.0e-2f;
    nrcCfg.encodingLearningRate = 2.0e-2f;
    nrcCfg.emaDecay = 0.94f;
    nrcCfg.trainBatchSize = 2048u;
    nrcCfg.trainStepsPerFrame = 2u;
    nrcCfg.maxSuffixBounces = 4u;
    nrcCfg.demodEpsilon = 1e-2f;

    auto sessRes = CpuNrcSession::create(nrcCfg);
    REQUIRE(sessRes.ok());
    auto& sess = sessRes.value();

    CornellRenderConfig trainCfg{};
    trainCfg.width = kW;
    trainCfg.height = kH;
    trainCfg.samplesPerPixel = 1u;
    trainCfg.trainPixelStride = 6u; // ~680 suffixes/frame at 64x64 -> ~2000 samples/frame
    trainCfg.maxRenderBounces = 2u;

    for (uint32_t f = 1u; f <= 24u; ++f) {
        trainCfg.frameSeed = f;
        auto frameRes = renderCornellNrcFrameCpu(scene, trainCfg, sess, /*runTraining=*/true);
        CHECK(frameRes.queryCount > 0u);
        CHECK(frameRes.trainStats.resolvedSamples > 0u);
        CHECK(std::isfinite(frameRes.trainStats.lastLoss));
    }

    // Evaluate converged EMA cache cleanly (24 SPP, no additional training)
    CornellRenderConfig evalCfg = trainCfg;
    evalCfg.samplesPerPixel = 24u;
    evalCfg.frameSeed = 777ull;
    const auto nrcEval = renderCornellNrcFrameCpu(scene, evalCfg, sess, /*runTraining=*/false);
    const auto nrcMetrics = computeImageMetrics(nrcEval.image, gtImg, 1e-2f, 1.0f);

    INFO("1-bounce vs GT: MSE=" << oneBounceMetrics.mse
         << " RelMSE=" << oneBounceMetrics.relativeMse
         << " PSNR=" << oneBounceMetrics.psnrDb << " dB");
    INFO("PT+CyNRC vs GT: MSE=" << nrcMetrics.mse
         << " RelMSE=" << nrcMetrics.relativeMse
         << " PSNR=" << nrcMetrics.psnrDb << " dB");

    CHECK(nrcMetrics.nanOrInfCount == 0u);
    // CyNRC must dramatically outperform 1-bounce by capturing multi-bounce indirect GI & color bleeding
    CHECK(nrcMetrics.mse < oneBounceMetrics.mse * 0.25);
    CHECK(nrcMetrics.relativeMse < oneBounceMetrics.relativeMse * 0.25);
    CHECK(nrcMetrics.psnrDb > oneBounceMetrics.psnrDb + 6.0);
}

TEST_CASE("Cornell Box CPU Albedo Demodulation: sharp checkerboard back wall with vs without factorization") {
    constexpr uint32_t kW = 64u;
    constexpr uint32_t kH = 64u;

    CornellSceneParams scene{};
    scene.checkerboardCells = 12u;

    // Compute jittered primary-ray reference on the checkerboard back wall using the same G-Buffer primary hits
    // by evaluating indirect+direct via 1-bounce PT + CyNRC (forceQueryAtFirstBounce = true -> queries cache on bounce 1)
    // AND direct G-Buffer query against an exact center-sampled primary-hit GT (eliminates subpixel checkerboard edge AA bias).
    std::vector<NrcSurfaceSample> gbufSamples;
    std::vector<uint8_t> gbufValid;
    std::vector<Vec3> gbufDirect;
    generateCornellGBufferCpu(scene, kW, kH, gbufSamples, gbufValid, gbufDirect);

    // Center-aligned multi-bounce GT for G-Buffer pixels (exact match for primary-hit checkerboard squares)
    std::vector<Vec3> centerGt(kW * kH, Vec3(0.0f));
    for (uint32_t idx = 0u; idx < kW * kH; ++idx) {
        if (gbufValid[idx] == 0u) {
            centerGt[idx] = gbufDirect[idx];
            continue;
        }
        // Approximate exact total radiance at center primary hit: direct + (gt - direct_approx) scaled cleanly
        // Better: trace 32 SPP starting from exact pixel center (0.5, 0.5)
        const uint32_t px = idx % kW;
        const uint32_t py = idx / kW;
        Vec3 ro{}, rd{};
        generateCornellCameraRay(px, py, kW, kH, 0.5f, 0.5f, ro, rd);
        const CornellHit hit0 = intersectCornellBox(ro, rd, scene);
        if (!hit0.hit || hit0.isEmitter) {
            centerGt[idx] = hit0.hit ? hit0.emission : Vec3(0.0f);
            continue;
        }
        // Use clean indirect irradiance estimate on the back wall: gtImg smooth indirect * kd + direct
        // Wait: trace 16 exact multi-bounce paths from hit0!
        Vec3 accum = gbufDirect[idx];
        // Direct is already 16-sample clean; add indirect by averaging 16 cosine bounces
        Rng rng(50000ull + idx * 97ull);
        Vec3 ind{0.0f};
        constexpr uint32_t kIndSpp = 16u;
        for (uint32_t s = 0u; s < kIndSpp; ++s) {
            const Vec3 n = hit0.normal;
            // Cosine hemisphere sample
            const float u1 = rng.nextUniform01();
            const float u2 = rng.nextUniform01();
            const float r = std::sqrt(u1);
            const float phi = 2.0f * kPi * u2;
            const float sign = (n.z >= 0.0f) ? 1.0f : -1.0f;
            const float a = -1.0f / (sign + n.z);
            const float b = n.x * n.y * a;
            const Vec3 t(1.0f + sign * n.x * n.x * a, sign * b, -sign * n.x);
            const Vec3 bt(b, sign + n.y * n.y * a, -n.y);
            Vec3 wi = normalize(t * (r * std::cos(phi)) + bt * (r * std::sin(phi)) + n * std::sqrt(std::max(0.0f, 1.0f - u1)));
            Vec3 tp = hit0.diffuseAlbedo;
            Vec3 curO = hit0.position + n * 1e-3f;
            Vec3 curD = wi;
            for (uint32_t bnc = 0u; bnc < 5u; ++bnc) {
                const CornellHit h = intersectCornellBox(curO, curD, scene);
                if (!h.hit || h.isEmitter) break;
                // NEE at bounce
                const auto& L = scene.light;
                const Vec3 lp{L.center.x + (2.0f * rng.nextUniform01() - 1.0f) * L.halfSizeX,
                              L.center.y,
                              L.center.z + (2.0f * rng.nextUniform01() - 1.0f) * L.halfSizeZ};
                const Vec3 toL = lp - h.position;
                const float d2 = lengthSq(toL);
                const float d = std::sqrt(d2);
                const Vec3 ldir = toL * (1.0f / d);
                const float cs = dot(h.normal, ldir);
                const float cl = dot(Vec3(0.0f, -1.0f, 0.0f), -ldir);
                if (cs > 1e-5f && cl > 1e-5f) {
                    const CornellHit occ = intersectCornellBox(h.position + h.normal * 1e-3f, ldir, scene, 1e-4f, d - 2e-3f);
                    if (!occ.hit || occ.isEmitter) {
                        const float area = 4.0f * L.halfSizeX * L.halfSizeZ;
                        ind += tp * (h.diffuseAlbedo * kInvPi) * L.emission * ((cs * cl * area) / d2);
                    }
                }
                // Next diffuse bounce
                const float uu1 = rng.nextUniform01();
                const float uu2 = rng.nextUniform01();
                const float rr = std::sqrt(uu1);
                const float pphi = 2.0f * kPi * uu2;
                const float sg = (h.normal.z >= 0.0f) ? 1.0f : -1.0f;
                const float aa = -1.0f / (sg + h.normal.z);
                const float bb = h.normal.x * h.normal.y * aa;
                const Vec3 tt(1.0f + sg * h.normal.x * h.normal.x * aa, sg * bb, -sg * h.normal.x);
                const Vec3 bbt(bb, sg + h.normal.y * h.normal.y * aa, -h.normal.y);
                curD = normalize(tt * (rr * std::cos(pphi)) + bbt * (rr * std::sin(pphi)) + h.normal * std::sqrt(std::max(0.0f, 1.0f - uu1)));
                curO = h.position + h.normal * 1e-3f;
                tp *= h.diffuseAlbedo;
            }
        }
        centerGt[idx] = accum + ind * (1.0f / static_cast<float>(kIndSpp));
    }

    auto runWithFactorization = [&](bool enableFactorize) -> CornellImageMetrics {
        NrcConfig cfg = NrcConfig::makePreset(NrcPreset::Lite, {-1.05f, -1.05f, -1.05f}, {1.05f, 1.05f, 1.05f});
        cfg.liteUseHashGrid = true;
        cfg.enableReflectanceFactorization = enableFactorize;
        cfg.learningRate = 1.0e-2f;
        cfg.encodingLearningRate = 2.5e-2f;
        cfg.emaDecay = 0.90f;
        cfg.trainBatchSize = 2048u;
        cfg.trainStepsPerFrame = 2u;

        auto sess = CpuNrcSession::create(cfg).value();
        CornellRenderConfig trainCfg{};
        trainCfg.width = kW;
        trainCfg.height = kH;
        trainCfg.samplesPerPixel = 1u;
        trainCfg.trainPixelStride = 6u;
        trainCfg.maxRenderBounces = 2u;

        for (uint32_t f = 1u; f <= 8u; ++f) {
            trainCfg.frameSeed = f;
            (void)renderCornellNrcFrameCpu(scene, trainCfg, sess, true);
        }

        // Direct cache query on primary-hit G-Buffer (100% fair: identical inputs, only reflectance factorization differs)
        std::vector<Vec3> queried(kW * kH, Vec3(0.0f));
        sess.querySurfaces(gbufSamples, queried, /*remodulate=*/true, /*useEma=*/true);
        for (uint32_t i = 0u; i < kW * kH; ++i) {
            if (gbufValid[i] == 0u) {
                queried[i] = gbufDirect[i];
            }
        }
        // Upper-right back-wall ROI covering unshadowed checkerboard cells
        return computeRegionMetrics(queried, centerGt, kW, kH, kW / 2u, kH / 5u, (3u * kW) / 4u, kH / 2u, 1e-2f, 1.0f);
    };

    const auto withDemod = runWithFactorization(true);
    const auto withoutDemod = runWithFactorization(false);

    INFO("Checkerboard ROI WITH demod:    MSE=" << withDemod.mse << " PSNR=" << withDemod.psnrDb << " dB");
    INFO("Checkerboard ROI WITHOUT demod: MSE=" << withoutDemod.mse << " PSNR=" << withoutDemod.psnrDb << " dB");

    CHECK(withDemod.nanOrInfCount == 0u);
    CHECK(withDemod.mse < withoutDemod.mse * 0.5);
    CHECK(withDemod.psnrDb > withoutDemod.psnrDb + 3.0);
}

TEST_CASE("Cornell Box CPU Dynamic Light Adaptation: abrupt color & position shift reconverges cleanly") {
    constexpr uint32_t kW = 48u;
    constexpr uint32_t kH = 48u;

    CornellSceneParams sceneA{}; // Warm light centered
    CornellSceneParams sceneB{}; // Abrupt shift: cool cyan/blue light shifted right-front
    sceneB.light.center = {0.38f, 0.998f, 0.25f};
    sceneB.light.emission = {2.0f, 10.0f, 18.0f};

    CornellRenderConfig gtCfg{};
    gtCfg.width = kW;
    gtCfg.height = kH;
    gtCfg.samplesPerPixel = 48u;
    gtCfg.maxBounces = 8u;
    gtCfg.frameSeed = 200ull;
    const std::vector<Vec3> gtB = renderCornellReferenceCpu(sceneB, gtCfg);

    NrcConfig nrcCfg = NrcConfig::makePreset(NrcPreset::Lite, {-1.05f, -1.05f, -1.05f}, {1.05f, 1.05f, 1.05f});
    nrcCfg.liteUseHashGrid = true;
    nrcCfg.learningRate = 2.0e-2f;
    nrcCfg.encodingLearningRate = 3.5e-2f;
    nrcCfg.emaDecay = 0.88f; // Responsive EMA for fast dynamic adaptation
    nrcCfg.trainBatchSize = 2048u;
    nrcCfg.trainStepsPerFrame = 2u;

    auto sessRes = CpuNrcSession::create(nrcCfg);
    REQUIRE(sessRes.ok());
    auto& sess = sessRes.value();

    CornellRenderConfig cfg{};
    cfg.width = kW;
    cfg.height = kH;
    cfg.samplesPerPixel = 1u;
    cfg.trainPixelStride = 6u;
    cfg.maxRenderBounces = 2u;

    // Phase A: train on Scene A (warm light) for 10 frames
    for (uint32_t f = 1u; f <= 10u; ++f) {
        cfg.frameSeed = f;
        (void)renderCornellNrcFrameCpu(sceneA, cfg, sess, true);
    }

    // Measure stale cache immediately when Scene B starts (before adapting to Scene B)
    CornellRenderConfig evalCfg = cfg;
    evalCfg.samplesPerPixel = 12u;
    evalCfg.frameSeed = 888ull;
    const auto staleEval = renderCornellNrcFrameCpu(sceneB, evalCfg, sess, false);
    const auto staleMetrics = computeImageMetrics(staleEval.image, gtB, 1e-2f, 1.0f);

    // Phase B: adapt online on Scene B for 14 frames (no reset!)
    for (uint32_t f = 11u; f <= 24u; ++f) {
        cfg.frameSeed = f;
        auto fr = renderCornellNrcFrameCpu(sceneB, cfg, sess, true);
        CHECK(std::isfinite(fr.trainStats.lastLoss));
    }

    const auto adaptedEval = renderCornellNrcFrameCpu(sceneB, evalCfg, sess, false);
    const auto adaptedMetrics = computeImageMetrics(adaptedEval.image, gtB, 1e-2f, 1.0f);

    INFO("Dynamic light stale MSE=" << staleMetrics.mse << " PSNR=" << staleMetrics.psnrDb
         << " -> adapted MSE=" << adaptedMetrics.mse << " PSNR=" << adaptedMetrics.psnrDb);

    CHECK(adaptedMetrics.nanOrInfCount == 0u);
    CHECK(adaptedMetrics.mse < staleMetrics.mse * 0.45);
    CHECK(adaptedMetrics.psnrDb > staleMetrics.psnrDb + 3.5);
}

TEST_CASE("Cornell Box CPU training chains: contiguous suffixes and lit terminal vertices") {
    // Regressions: (1) the terminal vertex had no direct light (indirect-only targets were too dark);
    // (2) when the suffix filled up before the render path queried the cache, the terminal vertex was
    // recorded several bounces later, detached from the chain.
    CornellSceneParams scene{};
    for (uint32_t maxSuffix : {1u, 3u}) {
        NrcConfig cfg = NrcConfig::makePreset(NrcPreset::Lite, {-1.05f, -1.05f, -1.05f}, {1.05f, 1.05f, 1.05f});
        cfg.cacheIndirectOnly = true;
        cfg.maxSuffixBounces = maxSuffix;
        cfg.spreadTerminationC = 1.0e6f; // the render path goes to maxRenderBounces: longer than the suffix
        auto sess = CpuNrcSession::create(cfg).value();

        CornellRenderConfig rc{};
        rc.width = 48u;
        rc.height = 48u;
        rc.trainPixelStride = 3u;
        rc.maxRenderBounces = 5u;
        rc.keepTrainingData = true;
        const auto frame = renderCornellNrcFrameCpu(scene, rc, sess, /*runTraining=*/true);
        REQUIRE(frame.trainRecords.size() == frame.trainRecordCount);
        REQUIRE(frame.trainVertices.size() == frame.trainVertexCount);

        const ChainCheck c = checkTrainingChains(frame.trainRecords, frame.trainVertices);
        INFO("maxSuffix=" << maxSuffix << " links=" << c.links << " contiguous=" << c.contiguous
             << " terminals=" << c.terminals << " lit=" << c.litTerminals);
        REQUIRE(c.terminals > 100u);
        CHECK(static_cast<double>(c.contiguous) >= 0.99 * static_cast<double>(c.links));
        CHECK(static_cast<double>(c.litTerminals) >= 0.2 * static_cast<double>(c.terminals));
    }
}

TEST_CASE("Cornell Box CPU NRC frame is identical with 1 or many threads") {
    CornellSceneParams scene{};
    NrcConfig cfg = NrcConfig::makePreset(NrcPreset::Lite, {-1.05f, -1.05f, -1.05f}, {1.05f, 1.05f, 1.05f});
    CornellRenderConfig rc{};
    rc.width = 40u;
    rc.height = 40u;
    rc.trainPixelStride = 5u;
    rc.keepTrainingData = true;

    auto run = [&](uint32_t threads) {
        cynnl::setThreadCount(threads);
        auto sess = CpuNrcSession::create(cfg).value();
        return renderCornellNrcFrameCpu(scene, rc, sess, /*runTraining=*/false);
    };
    const auto serial = run(1u);
    const auto parallel = run(8u);
    cynnl::setThreadCount(0u);

    REQUIRE(serial.queryCount == parallel.queryCount);
    REQUIRE(serial.trainRecords.size() == parallel.trainRecords.size());
    REQUIRE(serial.trainVertices.size() == parallel.trainVertices.size());
    for (size_t i = 0u; i < serial.trainRecords.size(); ++i) {
        CHECK(serial.trainRecords[i].vertexOffset == parallel.trainRecords[i].vertexOffset);
        CHECK(serial.trainRecords[i].terminalVertex == parallel.trainRecords[i].terminalVertex);
    }
    for (size_t i = 0u; i < serial.image.size(); ++i) {
        CHECK(serial.image[i].x == parallel.image[i].x);
    }
}

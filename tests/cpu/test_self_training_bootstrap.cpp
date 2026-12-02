// Copyright (c) 2026 CyNRC Contributors
// SPDX-License-Identifier: MIT

#include <doctest/doctest.h>

#include "cynrc/core/cpu_session.hpp"

#include <cmath>
#include <limits>
#include <vector>

using namespace cynrc;

namespace {

NrcTrainVertex makeTestVertex(Vec3 pos, Vec3 kd, Vec3 direct, Vec3 bounceW, uint32_t flags = kNrcVertexFlagValid) {
    NrcTrainVertex v{};
    pos.storeTo(v.position);
    v.roughness = 0.8f;
    Vec3(0.0f, 0.0f, 1.0f).storeTo(v.viewDir);
    v.flags = flags;
    Vec3(0.0f, 1.0f, 0.0f).storeTo(v.normal);
    kd.storeTo(v.diffuseAlbedo);
    Vec3(0.0f).storeTo(v.specularAlbedo);
    direct.storeTo(v.directRadiance);
    bounceW.storeTo(v.bounceThroughput);
    return v;
}

} // namespace

TEST_CASE("Self-Training Backward Resolution: exact multi-bounce recurrence + EMA bootstrap") {
    NrcConfig cfg = NrcConfig::makePreset(NrcPreset::Lite, {-1.0f, -1.0f, -1.0f}, {1.0f, 1.0f, 1.0f});
    cfg.demodEpsilon = 1e-3f;
    cfg.enableReflectanceFactorization = true;
    cfg.maxTrainRadiance = 100.0f;

    auto sessRes = CpuNrcSession::create(cfg);
    REQUIRE(sessRes.ok());
    auto& sess = sessRes.value();

    // Build a 3-vertex suffix v0 -> v1 -> v2 + terminal bootstrap vertex vTerm
    std::vector<NrcTrainVertex> vertices;
    vertices.push_back(makeTestVertex({-0.5f, 0.0f, 0.0f}, {0.8f, 0.4f, 0.2f}, {0.4f, 0.2f, 0.1f}, {0.8f, 0.4f, 0.2f}));
    vertices.push_back(makeTestVertex({ 0.0f, 0.2f, 0.0f}, {0.5f, 0.5f, 0.5f}, {0.3f, 0.3f, 0.3f}, {0.5f, 0.5f, 0.5f}));
    vertices.push_back(makeTestVertex({ 0.5f, 0.4f, 0.0f}, {0.6f, 0.6f, 0.6f}, {0.2f, 0.1f, 0.05f}, {0.6f, 0.6f, 0.6f}));
    vertices.push_back(makeTestVertex({ 0.7f, 0.5f, 0.1f}, {0.7f, 0.7f, 0.7f}, {0.0f, 0.0f, 0.0f}, {0.0f, 0.0f, 0.0f},
                                      kNrcVertexFlagValid | kNrcVertexFlagTerminal));

    NrcTrainRecord rec{};
    rec.vertexOffset = 0u;
    rec.vertexCount = 3u;
    rec.terminalVertex = 3u;
    rec.flags = kNrcRecordFlagHasBootstrap;

    // Query the exact EMA prediction at terminal vertex
    NrcSurfaceSample termSample{};
    termSample.position = Vec3(vertices[3].position);
    termSample.viewDir = Vec3(vertices[3].viewDir);
    termSample.normal = Vec3(vertices[3].normal);
    termSample.roughness = vertices[3].roughness;
    termSample.diffuseAlbedo = Vec3(vertices[3].diffuseAlbedo);
    termSample.specularAlbedo = Vec3(vertices[3].specularAlbedo);
    const Vec3 bootScattered = sess.querySurface(termSample, /*useEma=*/true);

    // Resolve backward targets with bootstrap enabled
    const ResolvedTrainingData resolved = sess.resolveTrainingTargets(std::span(&rec, 1), vertices, /*allowBootstrap=*/true);
    REQUIRE(resolved.sampleCount == 3u);
    REQUIRE(resolved.bootstrapCount == 1u);

    // Note: backward loop emits vertices in order v2 (idx 0), v1 (idx 1), v0 (idx 2)
    const Vec3 scat2 = Vec3(vertices[2].directRadiance) + Vec3(vertices[2].bounceThroughput) * bootScattered;
    const Vec3 scat1 = Vec3(vertices[1].directRadiance) + Vec3(vertices[1].bounceThroughput) * scat2;
    const Vec3 scat0 = Vec3(vertices[0].directRadiance) + Vec3(vertices[0].bounceThroughput) * scat1;

    const Vec3 exp2 = demodulateRadiance(scat2, Vec3(vertices[2].diffuseAlbedo), Vec3(0.0f), cfg.demodEpsilon, true);
    const Vec3 exp1 = demodulateRadiance(scat1, Vec3(vertices[1].diffuseAlbedo), Vec3(0.0f), cfg.demodEpsilon, true);
    const Vec3 exp0 = demodulateRadiance(scat0, Vec3(vertices[0].diffuseAlbedo), Vec3(0.0f), cfg.demodEpsilon, true);

    for (uint32_t c = 0u; c < 3u; ++c) {
        CHECK(resolved.targets[0u * 3u + c] == doctest::Approx(exp2[c]).epsilon(1e-4));
        CHECK(resolved.targets[1u * 3u + c] == doctest::Approx(exp1[c]).epsilon(1e-4));
        CHECK(resolved.targets[2u * 3u + c] == doctest::Approx(exp0[c]).epsilon(1e-4));
    }

    // Without bootstrap: terminal contribution must be strictly 0
    const ResolvedTrainingData noBoot = sess.resolveTrainingTargets(std::span(&rec, 1), vertices, /*allowBootstrap=*/false);
    REQUIRE(noBoot.sampleCount == 3u);
    REQUIRE(noBoot.bootstrapCount == 0u);
    const Vec3 exp2NoBoot = demodulateRadiance(Vec3(vertices[2].directRadiance), Vec3(vertices[2].diffuseAlbedo), Vec3(0.0f), cfg.demodEpsilon, true);
    CHECK(noBoot.targets[0] == doctest::Approx(exp2NoBoot.x).epsilon(1e-5));
}

TEST_CASE("Self-Training Bootstrapping: Infinite-bounce furnace geometric series convergence") {
    // White furnace: direct = 0.2, albedo = 0.5 at every bounce -> exact infinite-bounce scattered = 0.2 / (1 - 0.5) = 0.4
    // Demodulated radiance = 0.4 / 0.5 = 0.8
    NrcConfig cfg = NrcConfig::makePreset(NrcPreset::Lite, {-1.0f, -1.0f, -1.0f}, {1.0f, 1.0f, 1.0f});
    cfg.demodEpsilon = 1e-4f;
    cfg.learningRate = 2.0e-3f;
    cfg.emaDecay = 0.92f;
    cfg.trainBatchSize = 256u;
    cfg.trainStepsPerFrame = 2u;
    cfg.bootstrapMinTrainSteps = 2u;

    auto sessRes = CpuNrcSession::create(cfg);
    REQUIRE(sessRes.ok());
    auto& sess = sessRes.value();

    // Online self-bootstrapping with fresh random 3D samples each frame (as in real path tracing)
    Rng rng(12345);
    std::vector<NrcTrainVertex> vertices;
    std::vector<NrcTrainRecord> records;
    vertices.reserve(512u);
    records.reserve(256u);

    for (int frame = 0; frame < 45; ++frame) {
        vertices.clear();
        records.clear();
        for (uint32_t i = 0u; i < 256u; ++i) {
            const Vec3 p0{rng.nextUniform(-0.8f, 0.8f), rng.nextUniform(-0.8f, 0.8f), rng.nextUniform(-0.8f, 0.8f)};
            const Vec3 p1{rng.nextUniform(-0.8f, 0.8f), rng.nextUniform(-0.8f, 0.8f), rng.nextUniform(-0.8f, 0.8f)};
            const uint32_t vOff = static_cast<uint32_t>(vertices.size());
            vertices.push_back(makeTestVertex(p0, {0.5f, 0.5f, 0.5f}, {0.2f, 0.2f, 0.2f}, {0.5f, 0.5f, 0.5f}));
            vertices.push_back(makeTestVertex(p1, {0.5f, 0.5f, 0.5f}, {0.0f, 0.0f, 0.0f}, {0.0f, 0.0f, 0.0f},
                                              kNrcVertexFlagValid | kNrcVertexFlagTerminal));
            NrcTrainRecord rec{};
            rec.vertexOffset = vOff;
            rec.vertexCount = 1u;
            rec.terminalVertex = vOff + 1u;
            rec.flags = kNrcRecordFlagHasBootstrap;
            records.push_back(rec);
        }

        auto stats = sess.resolveAndTrain(records, vertices);
        CHECK(stats.resolvedSamples == 256u);
        CHECK(std::isfinite(stats.lastLoss));
    }

    // Verify converged infinite-bounce scattered radiance averaged over 32 interior probes is close to 0.40
    // (far above 1-bounce 0.20, proving self-bootstrapping converges to the infinite geometric series!)
    Vec3 meanPred{0.0f, 0.0f, 0.0f};
    constexpr uint32_t kProbes = 32u;
    for (uint32_t i = 0u; i < kProbes; ++i) {
        NrcSurfaceSample probe{};
        probe.position = {rng.nextUniform(-0.7f, 0.7f), rng.nextUniform(-0.7f, 0.7f), rng.nextUniform(-0.7f, 0.7f)};
        probe.viewDir = {0.0f, 0.0f, 1.0f};
        probe.normal = {0.0f, 1.0f, 0.0f};
        probe.roughness = 0.8f;
        probe.diffuseAlbedo = {0.5f, 0.5f, 0.5f};
        meanPred += sess.querySurface(probe, /*useEma=*/true);
    }
    meanPred *= (1.0f / static_cast<float>(kProbes));

    INFO("Furnace infinite-bounce meanPred=(" << meanPred.x << ", " << meanPred.y << ", " << meanPred.z << "), exact=0.40");
    CHECK(meanPred.x == doctest::Approx(0.40f).epsilon(0.06));
    CHECK(meanPred.y == doctest::Approx(0.40f).epsilon(0.06));
    CHECK(meanPred.z == doctest::Approx(0.40f).epsilon(0.06));

    // Verify resetCache cleanly resets state
    REQUIRE(sess.resetCache(999ull).ok());
    CHECK(sess.frameIndex() == 0ull);
    CHECK(sess.totalTrainSteps() == 0ull);
}

TEST_CASE("Self-Training Safety: NaN/Inf filtering and HDR firefly clamping") {
    NrcConfig cfg = NrcConfig::makePreset(NrcPreset::Lite);
    cfg.maxTrainRadiance = 10.0f;
    auto sessRes = CpuNrcSession::create(cfg);
    REQUIRE(sessRes.ok());
    auto& sess = sessRes.value();

    const float nanVal = std::numeric_limits<float>::quiet_NaN();
    const float infVal = std::numeric_limits<float>::infinity();
    std::vector<NrcTrainVertex> vertices;
    vertices.push_back(makeTestVertex({0.0f, 0.0f, 0.0f}, {0.5f, 0.5f, 0.5f}, {nanVal, infVal, 50000.0f}, {0.0f, 0.0f, 0.0f}));
    NrcTrainRecord rec{0u, 1u, kInvalidIndex, 0u};

    const auto resolved = sess.resolveTrainingTargets(std::span(&rec, 1), vertices, false);
    REQUIRE(resolved.sampleCount == 1u);
    CHECK(std::isfinite(resolved.targets[0]));
    CHECK(std::isfinite(resolved.targets[1]));
    CHECK(std::isfinite(resolved.targets[2]));
    CHECK(resolved.targets[0] == 0.0f);
    CHECK(resolved.targets[1] == 0.0f);
    CHECK(resolved.targets[2] <= 10.0f);
}

// Copyright (c) 2026 CyNRC Contributors
// SPDX-License-Identifier: MIT

#include <doctest/doctest.h>

#include "cynrc/core/cornell_scene.hpp"
#include "cynrc/core/cpu_session.hpp"
#include "cynrc/vk/session.hpp"
#include "vk_test_harness.hpp"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <limits>
#include <vector>

using namespace cynrc;
using namespace cynrc::vk;
using namespace cynrc::vk::test;

namespace {

std::vector<NrcQuery> makeRandomQueries(uint32_t count, uint32_t maxPixels, uint64_t seed) {
    Rng rng(seed);
    std::vector<NrcQuery> out(count);
    for (uint32_t i = 0u; i < count; ++i) {
        NrcQuery& q = out[i];
        Vec3 pos{rng.nextUniform(-1.5f, 1.5f), rng.nextUniform(-1.5f, 1.5f), rng.nextUniform(-1.5f, 1.5f)};
        Vec3 wo = normalize(Vec3{rng.nextUniform(-1.0f, 1.0f), rng.nextUniform(-1.0f, 1.0f), rng.nextUniform(-1.0f, 1.0f)});
        Vec3 n = normalize(Vec3{rng.nextUniform(-1.0f, 1.0f), rng.nextUniform(-1.0f, 1.0f), rng.nextUniform(-1.0f, 1.0f)});
        Vec3 kd{rng.nextUniform(0.05f, 0.9f), rng.nextUniform(0.05f, 0.9f), rng.nextUniform(0.05f, 0.9f)};
        Vec3 ks{rng.nextUniform(0.0f, 0.25f), rng.nextUniform(0.0f, 0.25f), rng.nextUniform(0.0f, 0.25f)};
        Vec3 tp{rng.nextUniform(0.1f, 0.9f), rng.nextUniform(0.1f, 0.9f), rng.nextUniform(0.1f, 0.9f)};

        pos.storeTo(q.position);
        q.roughness = rng.nextUniform(0.05f, 1.0f);
        wo.storeTo(q.viewDir);
        q.pixelIndex = (i % 7u == 0u) ? (i / 7u) : (i % maxPixels); // Mix unique & duplicate pixels (multi-SPP!)
        n.storeTo(q.normal);
        q.flags = (i % 19u == 0u) ? 0u : kNrcQueryFlagValid;
        if (i % 23u == 0u) {
            q.flags |= kNrcQueryFlagSkipDemod;
        }
        kd.storeTo(q.diffuseAlbedo);
        ks.storeTo(q.specularAlbedo);
        tp.storeTo(q.throughput);
    }
    return out;
}

} // namespace

TEST_CASE("GPU Parity Mode 1: PrepareQueries + CyNNL InferIndirect + CompositeQueries (all presets & space modes)") {
    auto& h = VkTestHarness::shared();
    REQUIRE_MESSAGE(h.ok(), h.initError());

    constexpr uint32_t kNumQueries = 256u;
    constexpr uint32_t kNumPixels = 160u;

    const std::array<std::pair<NrcPreset, SpaceMappingMode>, 3> cases = {{
        {NrcPreset::Ultra,    SpaceMappingMode::AabbLinear},
        {NrcPreset::Balanced, SpaceMappingMode::SphericalContraction},
        {NrcPreset::Lite,     SpaceMappingMode::LogContraction}
    }};

    for (const auto& [preset, mapping] : cases) {
        NrcConfig cfg = NrcConfig::makePreset(preset, {-1.0f, -1.0f, -1.0f}, {1.0f, 1.0f, 1.0f});
        cfg.spaceMapping = mapping;
        cfg.seed = 777ull + static_cast<uint64_t>(preset);

        auto cpuRes = CpuNrcSession::create(cfg);
        REQUIRE(cpuRes.ok());
        auto& cpu = cpuRes.value();

        // Warm up weights with a few random values so output isn't tiny
        {
            auto queriesTmp = makeRandomQueries(64u, 64u, 101ull);
            std::vector<NrcTrainVertex> vtx(64u);
            std::vector<NrcTrainRecord> rec(64u);
            for (uint32_t i = 0u; i < 64u; ++i) {
                std::memcpy(vtx[i].position, queriesTmp[i].position, 12);
                vtx[i].roughness = queriesTmp[i].roughness;
                std::memcpy(vtx[i].viewDir, queriesTmp[i].viewDir, 12);
                vtx[i].flags = kNrcVertexFlagValid;
                std::memcpy(vtx[i].normal, queriesTmp[i].normal, 12);
                std::memcpy(vtx[i].diffuseAlbedo, queriesTmp[i].diffuseAlbedo, 12);
                Vec3(0.4f, 0.25f, 0.15f).storeTo(vtx[i].directRadiance);
                rec[i] = NrcTrainRecord{i, 1u, kInvalidIndex, 0u};
            }
            (void)cpu.resolveAndTrain(rec, vtx, 4u);
        }

        VkNrcCreateInfo vci{};
        vci.config = cfg;
        vci.maxQueries = 512u;
        vci.maxTrainRecords = 256u;
        vci.maxTrainVertices = 1024u;
        vci.maxRasterWidth = 64u;
        vci.maxRasterHeight = 64u;
        auto vkRes = VkNrcSession::create(h.ctx(), vci);
        REQUIRE(vkRes.ok());
        auto& vkSess = vkRes.value();
        REQUIRE(vkSess.uploadFromCpu(h.queue(), h.commandPool(), cpu).ok());

        const auto queries = makeRandomQueries(kNumQueries, kNumPixels, 4242ull);

        // Initial HDR framebuffer (non-zero direct lighting already present)
        std::vector<Vec3> cpuFb(kNumPixels);
        std::vector<float> gpuFbInit(kNumPixels * 4u, 0.0f);
        for (uint32_t p = 0u; p < kNumPixels; ++p) {
            cpuFb[p] = Vec3(0.1f + 0.002f * static_cast<float>(p), 0.2f, 0.05f);
            gpuFbInit[p * 4u + 0u] = cpuFb[p].x;
            gpuFbInit[p * 4u + 1u] = cpuFb[p].y;
            gpuFbInit[p * 4u + 2u] = cpuFb[p].z;
            gpuFbInit[p * 4u + 3u] = 1.0f;
        }

        // GPU inference runs in FP16 (CoopMat/CoopVec/Fp16); compare against FP16-emulated CPU reference
        cpu.resolveQueries(queries, cpuFb, /*useEma=*/true, cynnl::CpuPrecisionMode::Fp16Emulated);

        // Upload queries, queryCount, and initial HDR framebuffer to GPU
        REQUIRE(h.copyToDeviceBuffer(vkSess.queryBuffer(), queries));
        const std::vector<uint32_t> qCount = {kNumQueries, 0u, 0u, 0u};
        REQUIRE(h.copyToDeviceBuffer(vkSess.queryCountBuffer(), qCount));
        auto gpuFbBuf = h.makeHostStorageBuffer(gpuFbInit);
        REQUIRE(gpuFbBuf.valid());

        auto st = h.recordAndSubmit([&](VkCommandBuffer cmd) {
            return vkSess.recordResolveQueries(cmd, gpuFbBuf.slice(), kNumPixels, /*useEma=*/true, /*useAtomicAccum=*/true);
        });
        REQUIRE(st.ok());

        std::vector<float> gpuFbOut(kNumPixels * 4u, 0.0f);
        REQUIRE(gpuFbBuf.downloadHost(gpuFbOut.data(), gpuFbOut.size() * sizeof(float)).ok());

        float maxAbsErr = 0.0f;
        for (uint32_t p = 0u; p < kNumPixels; ++p) {
            for (uint32_t c = 0u; c < 3u; ++c) {
                const float g = gpuFbOut[p * 4u + c];
                REQUIRE(std::isfinite(g));
                maxAbsErr = std::max(maxAbsErr, std::fabs(g - cpuFb[p][c]));
            }
        }
        INFO("Mode 1 parity preset=" << static_cast<int>(preset)
             << " mapping=" << static_cast<int>(mapping)
             << " maxAbsErr=" << maxAbsErr);
        CHECK(maxAbsErr < 1.5e-2f);
    }
}

TEST_CASE("GPU Parity Self-Training: PrepareBootstrap + ResolveTrainingTargets (total & indirect-only + NaN/HDR clamp)") {
    auto& h = VkTestHarness::shared();
    REQUIRE_MESSAGE(h.ok(), h.initError());

    for (bool indirectOnly : {false, true}) {
        NrcConfig cfg = NrcConfig::makePreset(NrcPreset::Balanced, {-1.0f, -1.0f, -1.0f}, {1.0f, 1.0f, 1.0f});
        cfg.cacheIndirectOnly = indirectOnly;
        cfg.maxTrainRadiance = 25.0f;
        cfg.demodEpsilon = 1e-2f;

        auto cpu = CpuNrcSession::create(cfg).value();
        // Give the EMA cache non-trivial non-zero output so bootstrap actually contributes!
        {
            std::vector<NrcTrainVertex> initV(32u);
            std::vector<NrcTrainRecord> initR(32u);
            Rng rng(99ull);
            for (uint32_t i = 0u; i < 32u; ++i) {
                Vec3(rng.nextUniform(-0.8f, 0.8f), rng.nextUniform(-0.8f, 0.8f), rng.nextUniform(-0.8f, 0.8f)).storeTo(initV[i].position);
                Vec3(0.0f, 0.0f, 1.0f).storeTo(initV[i].viewDir);
                Vec3(0.0f, 1.0f, 0.0f).storeTo(initV[i].normal);
                Vec3(0.7f, 0.6f, 0.5f).storeTo(initV[i].diffuseAlbedo);
                Vec3(0.5f, 0.4f, 0.3f).storeTo(initV[i].directRadiance);
                initV[i].roughness = 0.6f;
                initV[i].flags = kNrcVertexFlagValid;
                initR[i] = NrcTrainRecord{i, 1u, kInvalidIndex, 0u};
            }
            (void)cpu.resolveAndTrain(initR, initV, 4u);
        }

        VkNrcCreateInfo vci{};
        vci.config = cfg;
        vci.maxQueries = 256u;
        vci.maxTrainRecords = 256u;
        vci.maxTrainVertices = 1024u;
        vci.maxRasterWidth = 64u;
        vci.maxRasterHeight = 64u;
        auto vkSess = VkNrcSession::create(h.ctx(), vci).value();
        REQUIRE(vkSess.uploadFromCpu(h.queue(), h.commandPool(), cpu).ok());

        // Build 48 suffixes of length 1..4 with unique positions (for exact sample matching),
        // mixing bootstrapped, non-bootstrapped, black surfaces, and NaN/firefly values.
        Rng rng(2026ull);
        std::vector<NrcTrainRecord> records;
        std::vector<NrcTrainVertex> vertices;
        for (uint32_t r = 0u; r < 48u; ++r) {
            const uint32_t len = 1u + (r % 4u);
            const uint32_t vOff = static_cast<uint32_t>(vertices.size());
            for (uint32_t k = 0u; k < len; ++k) {
                NrcTrainVertex v{};
                // Distinct deterministic X coordinate so each emitted sample can be matched uniquely
                const float uniqueX = -0.95f + 1.9f * (static_cast<float>(vOff + k) / 250.0f);
                Vec3(uniqueX, rng.nextUniform(-0.8f, 0.8f), rng.nextUniform(-0.8f, 0.8f)).storeTo(v.position);
                v.roughness = rng.nextUniform(0.1f, 0.95f);
                normalize(Vec3(rng.nextUniform(-1, 1), rng.nextUniform(-1, 1), rng.nextUniform(-1, 1))).storeTo(v.viewDir);
                normalize(Vec3(rng.nextUniform(-1, 1), rng.nextUniform(-1, 1), rng.nextUniform(-1, 1))).storeTo(v.normal);
                v.flags = kNrcVertexFlagValid;
                Vec3(rng.nextUniform(0.1f, 0.9f), rng.nextUniform(0.1f, 0.9f), rng.nextUniform(0.1f, 0.9f)).storeTo(v.diffuseAlbedo);
                Vec3(rng.nextUniform(0.0f, 0.2f), rng.nextUniform(0.0f, 0.2f), rng.nextUniform(0.0f, 0.2f)).storeTo(v.specularAlbedo);
                Vec3(rng.nextUniform(0.0f, 1.5f), rng.nextUniform(0.0f, 1.5f), rng.nextUniform(0.0f, 1.5f)).storeTo(v.directRadiance);
                Vec3(rng.nextUniform(0.1f, 0.8f), rng.nextUniform(0.1f, 0.8f), rng.nextUniform(0.1f, 0.8f)).storeTo(v.bounceThroughput);
                if (r == 5u && k == 0u) {
                    v.directRadiance[0] = std::numeric_limits<float>::quiet_NaN();
                    v.directRadiance[1] = 10000.0f; // Firefly -> must clamp cleanly
                }
                vertices.push_back(v);
            }

            NrcTrainRecord rec{};
            rec.vertexOffset = vOff;
            rec.vertexCount = len;
            if ((r % 3u) != 0u) {
                NrcTrainVertex tv{};
                Vec3(rng.nextUniform(-0.8f, 0.8f), rng.nextUniform(-0.8f, 0.8f), rng.nextUniform(-0.8f, 0.8f)).storeTo(tv.position);
                tv.roughness = 0.7f;
                Vec3(0.0f, 0.0f, 1.0f).storeTo(tv.viewDir);
                Vec3(0.0f, 1.0f, 0.0f).storeTo(tv.normal);
                tv.flags = kNrcVertexFlagValid | kNrcVertexFlagTerminal;
                Vec3(0.6f, 0.5f, 0.4f).storeTo(tv.diffuseAlbedo);
                Vec3(0.2f, 0.15f, 0.1f).storeTo(tv.directRadiance);
                rec.terminalVertex = static_cast<uint32_t>(vertices.size());
                rec.flags = kNrcRecordFlagHasBootstrap;
                vertices.push_back(tv);
            }
            records.push_back(rec);
        }

        const auto cpuResolved = cpu.resolveTrainingTargets(records, vertices, /*allowBootstrap=*/true);
        REQUIRE(cpuResolved.sampleCount > 0u);

        REQUIRE(h.copyToDeviceBuffer(vkSess.trainRecordBuffer(), records));
        REQUIRE(h.copyToDeviceBuffer(vkSess.trainVertexBuffer(), vertices));
        const std::vector<uint32_t> recCnt = {static_cast<uint32_t>(records.size()), 0u, 0u, 0u};
        const std::vector<uint32_t> vtxCnt = {static_cast<uint32_t>(vertices.size()), 0u, 0u, 0u};
        REQUIRE(h.copyToDeviceBuffer(vkSess.trainRecordCountBuffer(), recCnt));
        REQUIRE(h.copyToDeviceBuffer(vkSess.trainVertexCountBuffer(), vtxCnt));

        auto st = h.recordAndSubmit([&](VkCommandBuffer cmd) {
            return vkSess.recordResolveTrainingOnly(cmd, /*allowBootstrap=*/true);
        });
        REQUIRE(st.ok());

        const auto gpuCountVec = h.readFromDeviceBuffer<uint32_t>(vkSess.resolvedTrainCountBuffer(), 1u);
        REQUIRE(gpuCountVec.size() == 1u);
        const uint32_t gpuSampleCount = gpuCountVec[0];
        REQUIRE(gpuSampleCount == cpuResolved.sampleCount);

        const auto gpuInputs = h.readFromDeviceBuffer<float>(vkSess.resolvedTrainInputsBuffer(),
                                                             static_cast<size_t>(gpuSampleCount) * kNrcInputDim);
        const auto gpuTargets = h.readFromDeviceBuffer<float>(vkSess.resolvedTrainTargetsBuffer(),
                                                              static_cast<size_t>(gpuSampleCount) * kNrcOutputDim);

        // Sort both CPU and GPU samples by input[0] (unique normalized X) for order-independent comparison
        auto makeOrder = [&](const std::vector<float>& inBuf, uint32_t n) {
            std::vector<uint32_t> ord(n);
            for (uint32_t i = 0u; i < n; ++i) ord[i] = i;
            std::sort(ord.begin(), ord.end(), [&](uint32_t a, uint32_t b) {
                return inBuf[a * kNrcInputDim] < inBuf[b * kNrcInputDim];
            });
            return ord;
        };

        const auto cpuOrd = makeOrder(cpuResolved.inputs, cpuResolved.sampleCount);
        const auto gpuOrd = makeOrder(gpuInputs, gpuSampleCount);

        float maxInErr = 0.0f;
        float maxTgtErr = 0.0f;
        for (uint32_t i = 0u; i < gpuSampleCount; ++i) {
            const uint32_t ci = cpuOrd[i];
            const uint32_t gi = gpuOrd[i];
            for (uint32_t d = 0u; d < kNrcInputDim; ++d) {
                maxInErr = std::max(maxInErr, std::fabs(gpuInputs[gi * kNrcInputDim + d] - cpuResolved.inputs[ci * kNrcInputDim + d]));
            }
            for (uint32_t c = 0u; c < kNrcOutputDim; ++c) {
                const float gt = gpuTargets[gi * kNrcOutputDim + c];
                REQUIRE(std::isfinite(gt));
                CHECK(gt <= cfg.maxTrainRadiance + 1e-4f);
                maxTgtErr = std::max(maxTgtErr, std::fabs(gt - cpuResolved.targets[ci * kNrcOutputDim + c]));
            }
        }
        INFO("ResolveTraining parity indirectOnly=" << indirectOnly
             << " samples=" << gpuSampleCount
             << " maxInErr=" << maxInErr << " maxTgtErr=" << maxTgtErr);
        CHECK(maxInErr < 1e-5f);
        CHECK(maxTgtErr < 5e-3f);
    }
}

TEST_CASE("GPU Parity Mode 2: Inline Slang (import cynrc FP16 + CoopVec) matches CPU") {
    auto& h = VkTestHarness::shared();
    REQUIRE_MESSAGE(h.ok(), h.initError());

    NrcConfig cfg = NrcConfig::makePreset(NrcPreset::Balanced, {-1.0f, -1.0f, -1.0f}, {1.0f, 1.0f, 1.0f});
    auto cpu = CpuNrcSession::create(cfg).value();
    // Run 3 training steps on CPU so weights are non-trivial
    {
        std::vector<NrcTrainVertex> v(64u);
        std::vector<NrcTrainRecord> r(64u);
        Rng rng(31415ull);
        for (uint32_t i = 0u; i < 64u; ++i) {
            Vec3(rng.nextUniform(-0.9f, 0.9f), rng.nextUniform(-0.9f, 0.9f), rng.nextUniform(-0.9f, 0.9f)).storeTo(v[i].position);
            Vec3(0.0f, 0.0f, 1.0f).storeTo(v[i].viewDir);
            Vec3(0.0f, 1.0f, 0.0f).storeTo(v[i].normal);
            Vec3(0.7f, 0.5f, 0.4f).storeTo(v[i].diffuseAlbedo);
            Vec3(0.6f, 0.35f, 0.2f).storeTo(v[i].directRadiance);
            v[i].roughness = 0.5f;
            v[i].flags = kNrcVertexFlagValid;
            r[i] = NrcTrainRecord{i, 1u, kInvalidIndex, 0u};
        }
        (void)cpu.resolveAndTrain(r, v, 3u);
    }

    VkNrcCreateInfo vci{};
    vci.config = cfg;
    vci.maxQueries = 256u;
    vci.maxTrainRecords = 128u;
    vci.maxTrainVertices = 512u;
    vci.maxRasterWidth = 64u;
    vci.maxRasterHeight = 64u;
    auto vkSess = VkNrcSession::create(h.ctx(), vci).value();
    REQUIRE(vkSess.uploadFromCpu(h.queue(), h.commandPool(), cpu).ok());
    // CyNNL 0.3 inline contract: the inline evaluator reads the live network buffers (no copy/sync).
    REQUIRE(vkSess.inlineWeights(/*useEma=*/true).valid);

    constexpr uint32_t kN = 128u;
    const auto queries = makeRandomQueries(kN, kN, 8888ull);
    std::vector<Vec3> cpuOut(kN);
    for (uint32_t i = 0u; i < kN; ++i) {
        NrcSurfaceSample s{};
        s.position = Vec3(queries[i].position);
        s.viewDir = Vec3(queries[i].viewDir);
        s.normal = Vec3(queries[i].normal);
        s.roughness = queries[i].roughness;
        s.diffuseAlbedo = Vec3(queries[i].diffuseAlbedo);
        s.specularAlbedo = Vec3(queries[i].specularAlbedo);
        cpuOut[i] = cpu.querySurface(s, /*useEma=*/true);
    }

    auto samplesBuf = h.makeHostStorageBuffer(queries);
    auto outBuf = h.makeEmptyHostStorageBuffer(kN * 4u * sizeof(float));

    // 1. Universal Inline FP16
    {
        auto st = h.recordAndSubmit([&](VkCommandBuffer cmd) {
            return vkSess.recordInlineEval(cmd, samplesBuf.slice(), outBuf.slice(), kN, /*preferCoopVec=*/false);
        });
        REQUIRE(st.ok());
        std::vector<float> gpuOut(kN * 4u, 0.0f);
        REQUIRE(outBuf.downloadHost(gpuOut.data(), gpuOut.size() * sizeof(float)).ok());

        float maxErr = 0.0f;
        for (uint32_t i = 0u; i < kN; ++i) {
            for (uint32_t c = 0u; c < 3u; ++c) {
                REQUIRE(std::isfinite(gpuOut[i * 4u + c]));
                maxErr = std::max(maxErr, std::fabs(gpuOut[i * 4u + c] - cpuOut[i][c]));
            }
        }
        INFO("Mode 2 Inline FP16 maxAbsErr=" << maxErr);
        CHECK(maxErr < 5e-3f);
    }

    // 2. VK_NV_cooperative_vector Inline (when supported, e.g., RTX 3090)
    if (vkSess.supportsInlineCoopVec()) {
        auto st = h.recordAndSubmit([&](VkCommandBuffer cmd) {
            return vkSess.recordInlineEval(cmd, samplesBuf.slice(), outBuf.slice(), kN, /*preferCoopVec=*/true);
        });
        REQUIRE(st.ok());
        std::vector<float> gpuOut(kN * 4u, 0.0f);
        REQUIRE(outBuf.downloadHost(gpuOut.data(), gpuOut.size() * sizeof(float)).ok());

        float maxErr = 0.0f;
        for (uint32_t i = 0u; i < kN; ++i) {
            for (uint32_t c = 0u; c < 3u; ++c) {
                REQUIRE(std::isfinite(gpuOut[i * 4u + c]));
                maxErr = std::max(maxErr, std::fabs(gpuOut[i * 4u + c] - cpuOut[i][c]));
            }
        }
        INFO("Mode 2 Inline CoopVec maxAbsErr=" << maxErr);
        CHECK(maxErr < 5e-3f);
    }
}

TEST_CASE("GPU Parity Mode 3: Raster GI (Full-res exact parity + Half/Quarter bilateral upsample)") {
    auto& h = VkTestHarness::shared();
    REQUIRE_MESSAGE(h.ok(), h.initError());

    constexpr uint32_t kW = 64u;
    constexpr uint32_t kH = 64u;
    constexpr uint32_t kPixels = kW * kH;

    CornellSceneParams scene{};
    std::vector<NrcSurfaceSample> gbufSamples;
    std::vector<uint8_t> gbufValid;
    std::vector<Vec3> gbufDirect;
    generateCornellGBufferCpu(scene, kW, kH, gbufSamples, gbufValid, gbufDirect);
    // Invalid pixels (sky, masked out) skip the network: the compacted inference must still map every
    // valid pixel to its own prediction.
    for (uint32_t i = 0u; i < kPixels; i += 7u) {
        gbufValid[i] = 0u;
    }

    NrcConfig cfg = NrcConfig::makePreset(NrcPreset::Lite, {-1.05f, -1.05f, -1.05f}, {1.05f, 1.05f, 1.05f});
    cfg.liteUseHashGrid = true;
    auto cpu = CpuNrcSession::create(cfg).value();
    // Train briefly on Cornell CPU so cache predicts meaningful indirect/total radiance
    {
        CornellRenderConfig rc{};
        rc.width = 48u;
        rc.height = 48u;
        rc.samplesPerPixel = 1u;
        rc.trainPixelStride = 6u;
        for (uint32_t f = 1u; f <= 6u; ++f) {
            rc.frameSeed = f;
            (void)renderCornellNrcFrameCpu(scene, rc, cpu, true);
        }
    }

    VkNrcCreateInfo vci{};
    vci.config = cfg;
    vci.maxQueries = 1024u;
    vci.maxTrainRecords = 512u;
    vci.maxTrainVertices = 2048u;
    vci.maxRasterWidth = kW;
    vci.maxRasterHeight = kH;
    auto vkSess = VkNrcSession::create(h.ctx(), vci).value();
    REQUIRE(vkSess.uploadFromCpu(h.queue(), h.commandPool(), cpu).ok());

    // Pack G-Buffer float4 arrays
    const Vec3 camPos{0.0f, 0.0f, 2.55f};
    std::vector<float> posRough(kPixels * 4u, 0.0f);
    std::vector<float> normValid(kPixels * 4u, 0.0f);
    std::vector<float> diffDepth(kPixels * 4u, 0.0f);
    std::vector<float> specPad(kPixels * 4u, 0.0f);

    for (uint32_t i = 0u; i < kPixels; ++i) {
        const auto& s = gbufSamples[i];
        posRough[i * 4u + 0u] = s.position.x;
        posRough[i * 4u + 1u] = s.position.y;
        posRough[i * 4u + 2u] = s.position.z;
        posRough[i * 4u + 3u] = s.roughness;

        normValid[i * 4u + 0u] = s.normal.x;
        normValid[i * 4u + 1u] = s.normal.y;
        normValid[i * 4u + 2u] = s.normal.z;
        normValid[i * 4u + 3u] = gbufValid[i] ? 1.0f : 0.0f;

        diffDepth[i * 4u + 0u] = s.diffuseAlbedo.x;
        diffDepth[i * 4u + 1u] = s.diffuseAlbedo.y;
        diffDepth[i * 4u + 2u] = s.diffuseAlbedo.z;
        diffDepth[i * 4u + 3u] = gbufValid[i] ? length(s.position - camPos) : 0.0f;

        specPad[i * 4u + 0u] = s.specularAlbedo.x;
        specPad[i * 4u + 1u] = s.specularAlbedo.y;
        specPad[i * 4u + 2u] = s.specularAlbedo.z;
    }

    auto bPosR = h.makeHostStorageBuffer(posRough);
    auto bNormV = h.makeHostStorageBuffer(normValid);
    auto bDiffD = h.makeHostStorageBuffer(diffDepth);
    auto bSpec = h.makeHostStorageBuffer(specPad);
    auto bOutFull = h.makeEmptyHostStorageBuffer(kPixels * 4u * sizeof(float));
    auto bOutQuarter = h.makeEmptyHostStorageBuffer(kPixels * 4u * sizeof(float));

    // CPU reference for Full-res
    std::vector<Vec3> cpuFull(kPixels, Vec3(0.0f));
    cpu.querySurfaces(gbufSamples, cpuFull, /*remodulate=*/true, /*useEma=*/true);
    for (uint32_t i = 0u; i < kPixels; ++i) {
        if (!gbufValid[i]) cpuFull[i] = Vec3(0.0f);
    }

    RasterGiInputs giIn{};
    giIn.gbufferPosRough = bPosR.slice();
    giIn.gbufferNormalValid = bNormV.slice();
    giIn.gbufferDiffuseDepth = bDiffD.slice();
    giIn.gbufferSpecular = bSpec.slice();
    giIn.cameraPos = camPos;
    giIn.width = kW;
    giIn.height = kH;

    // 1. Full-res exact CPU vs GPU parity
    giIn.resolution = RasterGiResolution::Full;
    REQUIRE(h.recordAndSubmit([&](VkCommandBuffer cmd) {
        return vkSess.recordRasterGi(cmd, giIn, bOutFull.slice(), /*useEma=*/true);
    }).ok());

    std::vector<float> gpuFullRaw(kPixels * 4u, 0.0f);
    REQUIRE(bOutFull.downloadHost(gpuFullRaw.data(), gpuFullRaw.size() * sizeof(float)).ok());

    float maxFullErr = 0.0f;
    std::vector<Vec3> gpuFullImg(kPixels);
    for (uint32_t i = 0u; i < kPixels; ++i) {
        gpuFullImg[i] = Vec3(gpuFullRaw[i * 4u + 0u], gpuFullRaw[i * 4u + 1u], gpuFullRaw[i * 4u + 2u]);
        for (uint32_t c = 0u; c < 3u; ++c) {
            REQUIRE(std::isfinite(gpuFullImg[i][c]));
            maxFullErr = std::max(maxFullErr, std::fabs(gpuFullImg[i][c] - cpuFull[i][c]));
        }
    }
    INFO("Mode 3 Raster GI Full-res maxAbsErr=" << maxFullErr);
    CHECK(maxFullErr < 5e-3f);

    // 2. Quarter-res + edge-aware bilateral upsample + full-res albedo remodulation
    giIn.resolution = RasterGiResolution::Quarter;
    REQUIRE(h.recordAndSubmit([&](VkCommandBuffer cmd) {
        return vkSess.recordRasterGi(cmd, giIn, bOutQuarter.slice(), /*useEma=*/true);
    }).ok());

    std::vector<float> gpuQuarterRaw(kPixels * 4u, 0.0f);
    REQUIRE(bOutQuarter.downloadHost(gpuQuarterRaw.data(), gpuQuarterRaw.size() * sizeof(float)).ok());

    std::vector<Vec3> gpuQuarterImg(kPixels);
    for (uint32_t i = 0u; i < kPixels; ++i) {
        gpuQuarterImg[i] = Vec3(gpuQuarterRaw[i * 4u + 0u], gpuQuarterRaw[i * 4u + 1u], gpuQuarterRaw[i * 4u + 2u]);
        REQUIRE(isFinite(gpuQuarterImg[i]));
    }

    const auto qMetrics = computeImageMetrics(gpuQuarterImg, gpuFullImg, 1e-2f, 1.0f);
    INFO("Mode 3 Raster GI Quarter+Bilateral vs Full: MSE=" << qMetrics.mse << " PSNR=" << qMetrics.psnrDb << " dB");
    CHECK(qMetrics.nanOrInfCount == 0u);
    CHECK(qMetrics.psnrDb > 24.0);

    // A G-buffer larger than the session's raster capacity is refused (it used to overflow).
    RasterGiInputs tooBig = giIn;
    tooBig.width = kW * 2u;
    tooBig.resolution = RasterGiResolution::Full;
    auto refused = h.recordAndSubmit([&](VkCommandBuffer cmd) {
        return vkSess.recordRasterGi(cmd, tooBig, bOutFull.slice(), /*useEma=*/true);
    });
    CHECK_FALSE(refused.ok());
}

TEST_CASE("GPU Online Training: recordTrain multi-step converges & resetCache resets cleanly") {
    auto& h = VkTestHarness::shared();
    REQUIRE_MESSAGE(h.ok(), h.initError());

    NrcConfig cfg = NrcConfig::makePreset(NrcPreset::Balanced, {-1.0f, -1.0f, -1.0f}, {1.0f, 1.0f, 1.0f});
    cfg.trainBatchSize = 512u;
    cfg.trainStepsPerFrame = 2u;
    cfg.learningRate = 1.0e-2f;
    cfg.encodingLearningRate = 2.0e-2f;
    cfg.emaDecay = 0.85f;

    VkNrcCreateInfo vci{};
    vci.config = cfg;
    vci.maxQueries = 512u;
    vci.maxTrainRecords = 512u;
    vci.maxTrainVertices = 1024u;
    vci.maxRasterWidth = 64u;
    vci.maxRasterHeight = 64u;
    auto vkSess = VkNrcSession::create(h.ctx(), vci).value();
    REQUIRE(vkSess.resetCache(h.queue(), h.commandPool(), 1234ull).ok());

    // Synthetic smooth 3D radiance field on GPU
    Rng rng(5555ull);
    std::vector<NrcTrainRecord> recs(256u);
    std::vector<NrcTrainVertex> vtxs(256u);
    for (uint32_t i = 0u; i < 256u; ++i) {
        const Vec3 p{rng.nextUniform(-0.8f, 0.8f), rng.nextUniform(-0.8f, 0.8f), rng.nextUniform(-0.8f, 0.8f)};
        p.storeTo(vtxs[i].position);
        vtxs[i].roughness = 0.8f;
        Vec3(0.0f, 0.0f, 1.0f).storeTo(vtxs[i].viewDir);
        Vec3(0.0f, 1.0f, 0.0f).storeTo(vtxs[i].normal);
        vtxs[i].flags = kNrcVertexFlagValid;
        Vec3(0.8f, 0.8f, 0.8f).storeTo(vtxs[i].diffuseAlbedo);
        // Smooth spatially-varying target radiance
        Vec3(0.4f + 0.25f * p.x, 0.35f + 0.2f * p.y, 0.3f + 0.15f * p.z).storeTo(vtxs[i].directRadiance);
        recs[i] = NrcTrainRecord{i, 1u, kInvalidIndex, 0u};
    }

    REQUIRE(h.copyToDeviceBuffer(vkSess.trainRecordBuffer(), recs));
    REQUIRE(h.copyToDeviceBuffer(vkSess.trainVertexBuffer(), vtxs));
    const std::vector<uint32_t> cnt = {256u, 0u, 0u, 0u};
    REQUIRE(h.copyToDeviceBuffer(vkSess.trainRecordCountBuffer(), cnt));
    REQUIRE(h.copyToDeviceBuffer(vkSess.trainVertexCountBuffer(), cnt));

    float firstLoss = 0.0f;
    float lastLoss = 0.0f;
    for (int f = 0; f < 16; ++f) {
        auto st = h.recordAndSubmit([&](VkCommandBuffer cmd) {
            return vkSess.recordTrain(cmd, /*stepsOverride=*/2u);
        });
        REQUIRE(st.ok());
        auto lossRes = vkSess.readLastLoss(h.queue(), h.commandPool());
        REQUIRE(lossRes.ok());
        REQUIRE(std::isfinite(lossRes.value()));
        if (f == 0) firstLoss = lossRes.value();
        lastLoss = lossRes.value();
    }

    INFO("GPU recordTrain firstLoss=" << firstLoss << " lastLoss=" << lastLoss);
    auto stepsRes = vkSess.readTotalTrainSteps(h.queue(), h.commandPool());
    REQUIRE(stepsRes.ok());
    CHECK(stepsRes.value() == 32ull);
    CHECK(lastLoss < firstLoss * 0.15f);

    REQUIRE(vkSess.resetCache(h.queue(), h.commandPool(), 9999ull).ok());
    CHECK(vkSess.frameIndex() == 0ull);
    auto stepsAfterReset = vkSess.readTotalTrainSteps(h.queue(), h.commandPool());
    REQUIRE(stepsAfterReset.ok());
    CHECK(stepsAfterReset.value() == 0ull);
}

TEST_CASE("GPU resetCache re-initializes exactly like a fresh CPU session (outputLayerInitScale, EMA = master)") {
    auto& h = VkTestHarness::shared();
    REQUIRE_MESSAGE(h.ok(), h.initError());

    NrcConfig cfg = NrcConfig::makePreset(NrcPreset::Balanced, {-1.0f, -1.0f, -1.0f}, {1.0f, 1.0f, 1.0f});
    constexpr uint64_t kSeed = 777ull;

    VkNrcCreateInfo vci{};
    vci.config = cfg;
    vci.maxQueries = 256u;
    vci.maxTrainRecords = 128u;
    vci.maxTrainVertices = 512u;
    vci.maxRasterWidth = 32u;
    vci.maxRasterHeight = 32u;
    auto vkSess = VkNrcSession::create(h.ctx(), vci).value();
    REQUIRE(vkSess.resetCache(h.queue(), h.commandPool(), kSeed).ok());

    NrcConfig refCfg = cfg;
    refCfg.seed = kSeed;
    auto cpuRef = CpuNrcSession::create(refCfg).value();
    auto cpuFromGpu = CpuNrcSession::create(cfg).value(); // other seed: fully overwritten by the download
    REQUIRE(vkSess.downloadToCpu(h.queue(), h.commandPool(), cpuFromGpu).ok());

    const auto queries = makeRandomQueries(64u, 64u, 31337ull);
    float maxErr = 0.0f;
    float maxEmaVsMaster = 0.0f;
    float maxMagnitude = 0.0f;
    for (const auto& q : queries) {
        NrcSurfaceSample s{};
        s.position = Vec3(q.position);
        s.viewDir = Vec3(q.viewDir);
        s.normal = Vec3(q.normal);
        s.roughness = q.roughness;
        s.diffuseAlbedo = Vec3(q.diffuseAlbedo);
        s.specularAlbedo = Vec3(q.specularAlbedo);
        const Vec3 ref = cpuRef.querySurface(s, /*useEma=*/true);
        const Vec3 refMaster = cpuRef.querySurface(s, /*useEma=*/false);
        const Vec3 gpu = cpuFromGpu.querySurface(s, /*useEma=*/true);
        for (uint32_t c = 0u; c < 3u; ++c) {
            REQUIRE(std::isfinite(gpu[c]));
            maxErr = std::max(maxErr, std::fabs(gpu[c] - ref[c]));
            maxEmaVsMaster = std::max(maxEmaVsMaster, std::fabs(ref[c] - refMaster[c]));
            maxMagnitude = std::max(maxMagnitude, std::fabs(ref[c]));
        }
    }
    INFO("resetCache parity maxErr=" << maxErr << " emaVsMaster=" << maxEmaVsMaster << " maxMagnitude=" << maxMagnitude);
    CHECK(maxErr < 1e-4f);
    CHECK(maxEmaVsMaster == 0.0f);
    // kNrcOutputLayerInitScale keeps the untrained cache near zero (no first-frame flash).
    CHECK(maxMagnitude < 1.0f);

    auto steps = vkSess.readTotalTrainSteps(h.queue(), h.commandPool());
    REQUIRE(steps.ok());
    CHECK(steps.value() == 0ull);
}

TEST_CASE("GPU recordTrain with no training samples leaves the cache untouched") {
    auto& h = VkTestHarness::shared();
    REQUIRE_MESSAGE(h.ok(), h.initError());

    NrcConfig cfg = NrcConfig::makePreset(NrcPreset::Balanced, {-1.0f, -1.0f, -1.0f}, {1.0f, 1.0f, 1.0f});
    cfg.trainStepsPerFrame = 2u;

    VkNrcCreateInfo vci{};
    vci.config = cfg;
    vci.maxQueries = 256u;
    vci.maxTrainRecords = 128u;
    vci.maxTrainVertices = 512u;
    vci.maxRasterWidth = 32u;
    vci.maxRasterHeight = 32u;
    auto vkSess = VkNrcSession::create(h.ctx(), vci).value();

    const std::vector<uint32_t> zero = {0u, 0u, 0u, 0u};
    for (int f = 0; f < 3; ++f) {
        REQUIRE(h.copyToDeviceBuffer(vkSess.trainRecordCountBuffer(), zero));
        REQUIRE(h.copyToDeviceBuffer(vkSess.trainVertexCountBuffer(), zero));
        auto st = h.recordAndSubmit([&](VkCommandBuffer cmd) { return vkSess.recordTrain(cmd); });
        REQUIRE_MESSAGE(st.ok(), st.message);
    }

    auto steps = vkSess.readTotalTrainSteps(h.queue(), h.commandPool());
    REQUIRE(steps.ok());
    CHECK(steps.value() == 0ull);
}

// Copyright (c) 2026 CyNRC Contributors
// SPDX-License-Identifier: MIT
//
// A1: the reaction of a Vulkan session to a scene change, against the CPU session.

#include <doctest/doctest.h>

#include "../scene_change_scene.hpp"
#include "cynrc/core/cpu_session.hpp"
#include "cynrc/vk/session.hpp"
#include "vk_test_harness.hpp"

#include <algorithm>
#include <cmath>
#include <string>
#include <vector>

using namespace cynrc;
using namespace cynrc::vk;
using namespace cynrc::vk::test;
using cynrc::test::LitZoneScene;

namespace {

constexpr uint32_t kSamples = 3000u;
constexpr float kOff = 0.02f;

VkNrcCreateInfo sceneCreateInfo() {
    VkNrcCreateInfo vci{};
    vci.config = LitZoneScene::config();
    vci.modes = kNrcModeInlineEval;
    vci.maxTrainRecords = 4096u;
    vci.maxTrainVertices = 4096u;
    return vci;
}

struct TrainFrame {
    std::vector<NrcTrainRecord> records;
    std::vector<NrcTrainVertex> vertices;
};

Status trainGpu(VkTestHarness& h, VkNrcSession& s, const TrainFrame& f, uint32_t steps = 0u) {
    const auto n = static_cast<uint32_t>(f.records.size());
    const std::vector<uint32_t> count{n, 0u, 0u, 0u};
    if (n > 0u) {
        REQUIRE(h.copyToDeviceBuffer(s.trainRecordBuffer(), f.records));
        REQUIRE(h.copyToDeviceBuffer(s.trainVertexBuffer(), f.vertices));
    }
    REQUIRE(h.copyToDeviceBuffer(s.trainRecordCountBuffer(), count));
    REQUIRE(h.copyToDeviceBuffer(s.trainVertexCountBuffer(), count));
    return h.recordAndSubmit([&](VkCommandBuffer cmd) { return s.recordTrain(cmd, steps); });
}

// Radiance of the EMA cache at the probes, read by the inline kernel (FP16 weights).
std::vector<Vec3> evalGpu(VkTestHarness& h, VkNrcSession& s, const std::vector<NrcSurfaceSample>& probes) {
    std::vector<NrcQuery> queries(probes.size());
    for (size_t i = 0u; i < probes.size(); ++i) {
        probes[i].position.storeTo(queries[i].position);
        probes[i].viewDir.storeTo(queries[i].viewDir);
        probes[i].diffuseAlbedo.storeTo(queries[i].diffuseAlbedo);
        probes[i].normal.storeTo(queries[i].normal);
        probes[i].specularAlbedo.storeTo(queries[i].specularAlbedo);
        queries[i].roughness = probes[i].roughness;
    }
    auto in = h.makeHostStorageBuffer(queries);
    auto out = h.makeHostStorageBuffer(std::vector<float>(probes.size() * 4u, 0.0f));
    const auto st = h.recordAndSubmit([&](VkCommandBuffer cmd) {
        return s.recordInlineEval(cmd, in.slice(), out.slice(), static_cast<uint32_t>(probes.size()));
    });
    REQUIRE_MESSAGE(st.ok(), st.message);
    std::vector<float> values(probes.size() * 4u);
    REQUIRE(out.downloadHost(values.data(), values.size() * sizeof(float)).ok());
    std::vector<Vec3> r(probes.size());
    for (size_t i = 0u; i < r.size(); ++i) {
        r[i] = Vec3(&values[i * 4u]);
    }
    return r;
}

double meanAbsDiff(const cynnl::Vector<float>& a, const cynnl::Vector<float>& b) {
    REQUIRE(a.size() == b.size());
    double sum = 0.0;
    for (size_t i = 0u; i < a.size(); ++i) {
        sum += std::fabs(static_cast<double>(a[i]) - b[i]);
    }
    return sum / static_cast<double>(std::max<size_t>(1u, a.size()));
}

} // namespace

TEST_CASE("A1: GPU, the cache follows a lamp switched off, like the CPU session") {
    auto& h = VkTestHarness::shared();
    REQUIRE_MESSAGE(h.ok(), h.initError());
    const LitZoneScene scene;
    const auto inside = scene.probes(512u, true);
    const auto outside = scene.probes(1024u, false);

    auto cpu = CpuNrcSession::create(LitZoneScene::config()).value();
    Rng rng(5ull);
    TrainFrame f;
    for (int i = 0; i < 60; ++i) {
        scene.frame(rng, kSamples, 1.0f, f.records, f.vertices);
        (void)cpu.resolveAndTrain(f.records, f.vertices);
    }
    auto plain = VkNrcSession::create(h.ctx(), sceneCreateInfo()).value();
    auto told = VkNrcSession::create(h.ctx(), sceneCreateInfo()).value();
    REQUIRE(plain.uploadFromCpu(h.queue(), h.commandPool(), cpu).ok());
    REQUIRE(cpu.notifySceneChange().ok());
    REQUIRE(told.uploadFromCpu(h.queue(), h.commandPool(), cpu).ok());
    CHECK_FALSE(plain.sceneReaction().active());
    CHECK(told.sceneReaction().framesLeft == 8u); // copied from the CPU session

    for (int i = 0; i < 4; ++i) {
        scene.frame(rng, kSamples, kOff, f.records, f.vertices);
        REQUIRE(trainGpu(h, plain, f).ok());
        REQUIRE(trainGpu(h, told, f).ok());
        (void)cpu.resolveAndTrain(f.records, f.vertices);
    }
    CHECK(told.sceneReaction().framesLeft == 4u);
    const double plainZone = scene.error(inside, evalGpu(h, plain, inside), kOff);
    const double toldZone = scene.error(inside, evalGpu(h, told, inside), kOff);
    const double toldOutside = scene.error(outside, evalGpu(h, told, outside), kOff);
    const double cpuZone = scene.error(cpu, inside, kOff);
    MESSAGE("GPU, error in the zone 4 frames after the lamp is off: " << plainZone << " without the call, " << toldZone
                                                                      << " with it (CPU " << cpuZone
                                                                      << "); outside " << toldOutside);
    CHECK(plainZone > 0.5);
    CHECK(toldZone < 0.25);
    CHECK(std::fabs(toldZone - cpuZone) < 0.08);
    CHECK(toldOutside < 0.16);
}

TEST_CASE("A1: GPU, a reacting step moves the EMA like the CPU, and the inference weights with it") {
    auto& h = VkTestHarness::shared();
    REQUIRE_MESSAGE(h.ok(), h.initError());
    const LitZoneScene scene;
    const auto probes = scene.probes(512u, false);
    auto cpu = CpuNrcSession::create(LitZoneScene::config()).value();
    Rng rng(8ull);
    TrainFrame f;
    for (int i = 0; i < 12; ++i) {
        scene.frame(rng, kSamples, 1.0f, f.records, f.vertices);
        (void)cpu.resolveAndTrain(f.records, f.vertices);
    }
    auto sess = VkNrcSession::create(h.ctx(), sceneCreateInfo()).value();
    REQUIRE(sess.uploadFromCpu(h.queue(), h.commandPool(), cpu).ok());
    const auto emaBefore = cpu.network().mlpEmaParams();
    const auto encBefore = cpu.network().encEmaParams();

    // One reacting step on both.
    REQUIRE(cpu.notifySceneChange(0.75f, 3u).ok());
    REQUIRE(sess.notifySceneChange(0.75f, 3u).ok());
    REQUIRE(trainGpu(h, sess, f, 1u).ok());
    (void)cpu.resolveAndTrain(f.records, f.vertices, 1u);
    auto readBack = CpuNrcSession::create(LitZoneScene::config()).value();
    REQUIRE(sess.downloadToCpu(h.queue(), h.commandPool(), readBack).ok());
    const double moved = meanAbsDiff(cpu.network().mlpEmaParams(), emaBefore);
    const double encMoved = meanAbsDiff(cpu.network().encEmaParams(), encBefore);
    CHECK(moved > 0.0);
    CHECK(encMoved > 0.0);
    CHECK(meanAbsDiff(readBack.network().mlpEmaParams(), cpu.network().mlpEmaParams()) < 0.1 * moved);
    CHECK(meanAbsDiff(readBack.network().encEmaParams(), cpu.network().encEmaParams()) < 0.1 * encMoved);

    // The FP16 weights that shaders read hold the same network as the EMA parameters.
    const auto sameWeights = [&](const std::string& when) {
        INFO(when);
        auto net = CpuNrcSession::create(LitZoneScene::config()).value();
        REQUIRE(sess.downloadToCpu(h.queue(), h.commandPool(), net).ok());
        std::vector<Vec3> expected(probes.size());
        net.querySurfaces(probes, expected);
        const auto got = evalGpu(h, sess, probes);
        double worst = 0.0;
        for (size_t i = 0u; i < got.size(); ++i) {
            worst = std::max(worst, static_cast<double>(std::fabs(luminance(got[i]) - luminance(expected[i]))));
        }
        CHECK(worst < 0.01);
    };
    sameWeights("after a reacting step");

    // A frame without samples changes nothing, but counts.
    const auto emaNow = readBack.network().mlpEmaParams();
    REQUIRE(trainGpu(h, sess, TrainFrame{}).ok());
    REQUIRE(sess.downloadToCpu(h.queue(), h.commandPool(), readBack).ok());
    CHECK(readBack.network().mlpEmaParams() == emaNow);
    CHECK(sess.sceneReaction().framesLeft == 1u);
    sameWeights("after an empty frame");

    // Frozen weights suspend the reaction; a reset ends it.
    sess.setWeightsFrozen(true);
    REQUIRE(trainGpu(h, sess, f).ok());
    CHECK(sess.sceneReaction().framesLeft == 1u);
    sess.setWeightsFrozen(false);
    const uint64_t before = sess.readTotalTrainSteps(h.queue(), h.commandPool()).value();
    REQUIRE(trainGpu(h, sess, f).ok());
    CHECK(sess.readTotalTrainSteps(h.queue(), h.commandPool()).value() == before + 7u); // 2 + 0.75 x (8 - 2)
    CHECK_FALSE(sess.sceneReaction().active());

    CHECK(sess.notifySceneChange(2.0f).code == StatusCode::InvalidArgument);
    CHECK_FALSE(sess.sceneReaction().active());
    REQUIRE(sess.notifySceneChange().ok());
    REQUIRE(sess.resetCache(h.queue(), h.commandPool()).ok());
    CHECK_FALSE(sess.sceneReaction().active());
}

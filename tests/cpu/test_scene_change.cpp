// Copyright (c) 2026 CyNRC Contributors
// SPDX-License-Identifier: MIT
//
// A1: a session told of a scene change shows the new light in a few frames.

#include <doctest/doctest.h>

#include "../scene_change_scene.hpp"
#include "cynrc/core/cpu_session.hpp"

#include <cmath>
#include <limits>
#include <utility>
#include <vector>

using namespace cynrc;
using cynrc::test::LitZoneScene;

namespace {

constexpr uint32_t kSamples = 3000u;

struct Trace {
    double zone = 0.0;    // error in the zone / outside it
    double outside = 0.0;
};

Trace measure(const LitZoneScene& scene, const CpuNrcSession& s, float light) {
    static const auto in = scene.probes(512u, true);
    static const auto out = scene.probes(1024u, false);
    return {scene.error(s, in, light), scene.error(s, out, light)};
}

void train(const LitZoneScene& scene, CpuNrcSession& s, Rng& rng, float light, uint32_t frames) {
    std::vector<NrcTrainRecord> rec;
    std::vector<NrcTrainVertex> vtx;
    for (uint32_t f = 0u; f < frames; ++f) {
        scene.frame(rng, kSamples, light, rec, vtx);
        (void)s.resolveAndTrain(rec, vtx);
    }
}

} // namespace

TEST_CASE("A1: a session told of a change of light shows the new light in a few frames") {
    // The same session and data twice, with and without the call: 60 frames, then the lamp of one zone (10 %
    // of the scene) is switched off or on.
    const LitZoneScene scene;
    for (const auto& [from, to] : {std::pair{1.0f, 0.02f}, std::pair{0.02f, 1.0f}}) {
        CAPTURE(to);
        const auto run = [&](bool notify, uint32_t frames, uint32_t moreFrames, Trace& after) {
            auto s = CpuNrcSession::create(LitZoneScene::config()).value();
            Rng rng(5ull);
            train(scene, s, rng, from, 60u);
            if (notify) {
                REQUIRE(s.notifySceneChange().ok());
            }
            train(scene, s, rng, to, frames);
            const Trace early = measure(scene, s, to);
            train(scene, s, rng, to, moreFrames);
            after = measure(scene, s, to);
            return early;
        };
        Trace plainLater{};
        Trace toldLater{};
        const Trace plain = run(false, 4u, 12u, plainLater);
        const Trace told = run(true, 4u, 12u, toldLater);
        MESSAGE("light " << from << " -> " << to << ", error in the zone / outside after 4 frames: " << plain.zone
                         << " / " << plain.outside << " without the call, " << told.zone << " / " << told.outside
                         << " with it; after 16 frames: " << plainLater.zone << " / " << plainLater.outside
                         << ", " << toldLater.zone << " / " << toldLater.outside);
        CHECK(plain.zone > 0.5); // training alone: most of the old light is still there
        CHECK(told.zone < 0.25);
        CHECK(told.zone < 0.4 * plain.zone);
        CHECK(told.outside < 0.16); // the rest of the scene stays usable
        CHECK(toldLater.zone < 0.6 * plainLater.zone);
        CHECK(toldLater.outside < 0.1);
    }
}

TEST_CASE("A1: a reaction raises the steps, shortens the average, then ends by itself") {
    const LitZoneScene scene;
    NrcConfig cfg = LitZoneScene::config();
    cfg.emaBiasCorrectedWarmup = false; // the full decay from the first step
    auto s = CpuNrcSession::create(cfg).value();
    auto plain = CpuNrcSession::create(cfg).value(); // the same steps, without a reaction
    Rng rng(6ull);
    std::vector<NrcTrainRecord> rec;
    std::vector<NrcTrainVertex> vtx;
    scene.frame(rng, 256u, 1.0f, rec, vtx);
    const uint32_t base = s.config().trainStepsPerFrame;
    REQUIRE(base == 2u);
    for (int f = 0; f < 10; ++f) {
        CHECK(s.resolveAndTrain(rec, vtx).stepsExecuted == base);
        (void)plain.resolveAndTrain(rec, vtx);
    }
    // Mean distance of the EMA weights to the trained weights.
    const auto lag = [](const CpuNrcSession& session) {
        const auto& ema = session.network().mlpEmaParams();
        const auto& trained = session.network().mlpMasterParams();
        double sum = 0.0;
        for (size_t i = 0u; i < ema.size(); ++i) {
            sum += std::fabs(static_cast<double>(ema[i]) - trained[i]);
        }
        return sum / static_cast<double>(ema.size());
    };

    REQUIRE(s.notifySceneChange(1.0f, 2u).ok());
    CHECK(s.sceneReaction().active());
    CHECK(s.resolveAndTrain(rec, vtx).stepsExecuted == 4u * base);
    (void)plain.resolveAndTrain(rec, vtx, 4u * base);
    CHECK(s.network().mlpMasterParams() == plain.network().mlpMasterParams());
    CHECK(lag(s) < 0.3 * lag(plain));
    CHECK(s.resolveAndTrain(rec, vtx, 3u).stepsExecuted == 3u); // the host's own step count is kept
    CHECK_FALSE(s.sceneReaction().active());
    CHECK(s.resolveAndTrain(rec, vtx).stepsExecuted == base);

    // Without training data, nothing moves.
    REQUIRE(s.notifySceneChange().ok());
    const auto ema = s.network().mlpEmaParams();
    CHECK(s.resolveAndTrain({}, {}).stepsExecuted == 0u);
    CHECK(s.network().mlpEmaParams() == ema);

    REQUIRE(s.resetCache().ok());
    CHECK_FALSE(s.sceneReaction().active());
}

TEST_CASE("A1: invalid scene changes are refused, valid ones are merged") {
    auto s = CpuNrcSession::create(LitZoneScene::config()).value();
    const float nan = std::numeric_limits<float>::quiet_NaN();
    for (const float intensity : {0.0f, -1.0f, 1.5f, nan}) {
        const Status st = s.notifySceneChange(intensity);
        CHECK(st.code == StatusCode::InvalidArgument);
        CHECK_FALSE(st.message.empty());
    }
    CHECK(s.notifySceneChange(1.0f, 0u).code == StatusCode::InvalidArgument);
    CHECK_FALSE(s.sceneReaction().active());

    REQUIRE(s.notifySceneChange(0.25f, 12u).ok());
    REQUIRE(s.notifySceneChange(0.5f, 4u).ok());
    CHECK(s.sceneReaction().intensity == 0.5f);
    CHECK(s.sceneReaction().framesLeft == 12u);

    // Steps at each intensity: 4 times the configuration, within [8, 16], never less than it.
    CHECK(NrcSceneReaction{}.trainSteps(2u) == 2u);
    CHECK(NrcSceneReaction{1.0f, 1u}.trainSteps(1u) == 8u);
    CHECK(NrcSceneReaction{1.0f, 1u}.trainSteps(2u) == 8u);
    CHECK(NrcSceneReaction{0.5f, 1u}.trainSteps(2u) == 5u);
    CHECK(NrcSceneReaction{1.0f, 1u}.trainSteps(8u) == 16u);
    CHECK(NrcSceneReaction{1.0f, 1u}.trainSteps(16u) == 16u);
}

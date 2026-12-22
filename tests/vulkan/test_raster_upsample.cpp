// Copyright (c) 2026 CyNRC Contributors
// SPDX-License-Identifier: MIT
//
// B2: raster GI at a reduced resolution, where no low-resolution tap looks like the pixel.

#include <doctest/doctest.h>

#include "cynrc/core/cpu_session.hpp"
#include "cynrc/vk/session.hpp"
#include "vk_test_harness.hpp"

#include <algorithm>
#include <cmath>
#include <vector>

using namespace cynrc;
using namespace cynrc::vk;
using namespace cynrc::vk::test;

namespace {

constexpr uint32_t kSize = 32u; // quarter resolution: 8 x 8 taps, at the pixels 4 x + 2

struct GBuffer {
    std::vector<float> posRough = std::vector<float>(kSize * kSize * 4u, 0.0f);
    std::vector<float> normalValid = std::vector<float>(kSize * kSize * 4u, 0.0f); // all sky
    std::vector<float> diffuseDepth = std::vector<float>(kSize * kSize * 4u, 0.0f);
    std::vector<float> specular = std::vector<float>(kSize * kSize * 4u, 0.0f);
    Vec3 camera{0.0f, 0.0f, -3.0f};

    void set(uint32_t x, uint32_t y, Vec3 position, Vec3 normal, float depth) {
        float* p = &posRough[(y * kSize + x) * 4u];
        position.storeTo(p);
        p[3] = 0.5f;
        float* n = &normalValid[(y * kSize + x) * 4u];
        normal.storeTo(n);
        n[3] = 1.0f;
        float* d = &diffuseDepth[(y * kSize + x) * 4u];
        Vec3(0.8f, 0.7f, 0.6f).storeTo(d); // one albedo: the outputs compare the cached radiance
        d[3] = depth;
    }
};

struct UpsampleFixture {
    VkTestHarness& h = VkTestHarness::shared();
    NrcConfig cfg;
    VkNrcSession session;

    // The same trained cache whatever the unit: the network only sees normalized positions.
    explicit UpsampleFixture(float unit = 1.0f) {
        REQUIRE_MESSAGE(h.ok(), h.initError());
        cfg = NrcConfig::makePreset(NrcPreset::Lite, Vec3(-1.0f) * unit, Vec3(1.0f) * unit);
        cfg.liteUseHashGrid = true;
        auto cpu = CpuNrcSession::create(cfg).value();
        Rng rng(11ull);
        std::vector<NrcTrainRecord> rec(1024u);
        std::vector<NrcTrainVertex> vtx(1024u);
        for (uint32_t i = 0u; i < 1024u; ++i) {
            const float x = rng.nextUniform(-1.0f, 1.0f);
            const float y = rng.nextUniform(-1.0f, 1.0f);
            const float z = rng.nextUniform(-1.0f, 1.0f);
            (Vec3(x, y, z) * unit).storeTo(vtx[i].position);
            Vec3(0.0f, 0.0f, -1.0f).storeTo(vtx[i].viewDir);
            Vec3(0.8f, 0.7f, 0.6f).storeTo(vtx[i].diffuseAlbedo);
            Vec3(0.6f + 0.4f * x, 0.6f + 0.4f * y, 0.5f + 0.4f * z).storeTo(vtx[i].directRadiance);
            rec[i] = NrcTrainRecord{i, 1u, kInvalidIndex, 0u};
        }
        for (int f = 0; f < 30; ++f) {
            (void)cpu.resolveAndTrain(rec, vtx, 4u);
        }
        VkNrcCreateInfo vci{};
        vci.config = cfg;
        vci.modes = kNrcModeRasterGi;
        vci.maxTrainRecords = 64u;
        vci.maxTrainVertices = 64u;
        vci.maxRasterWidth = kSize;
        vci.maxRasterHeight = kSize;
        session = VkNrcSession::create(h.ctx(), vci).value();
        REQUIRE(session.uploadFromCpu(h.queue(), h.commandPool(), cpu).ok());
    }

    std::vector<Vec3> render(const GBuffer& g, RasterGiResolution resolution) {
        auto pr = h.makeHostStorageBuffer(g.posRough);
        auto nv = h.makeHostStorageBuffer(g.normalValid);
        auto dd = h.makeHostStorageBuffer(g.diffuseDepth);
        auto sp = h.makeHostStorageBuffer(g.specular);
        auto out = h.makeEmptyHostStorageBuffer(kSize * kSize * 4u * sizeof(float));
        RasterGiInputs in{};
        in.gbufferPosRough = pr.slice();
        in.gbufferNormalValid = nv.slice();
        in.gbufferDiffuseDepth = dd.slice();
        in.gbufferSpecular = sp.slice();
        in.cameraPos = g.camera;
        in.width = kSize;
        in.height = kSize;
        in.resolution = resolution;
        const auto st = h.recordAndSubmit([&](VkCommandBuffer cmd) { return session.recordRasterGi(cmd, in, out.slice()); });
        REQUIRE_MESSAGE(st.ok(), st.message);
        std::vector<float> raw(kSize * kSize * 4u);
        REQUIRE(out.downloadHost(raw.data(), raw.size() * sizeof(float)).ok());
        std::vector<Vec3> image(kSize * kSize);
        for (size_t i = 0u; i < image.size(); ++i) {
            image[i] = Vec3(&raw[i * 4u]);
        }
        return image;
    }
};

double difference(Vec3 a, Vec3 b) {
    const Vec3 d = a - b;
    return std::max({std::fabs(d.x), std::fabs(d.y), std::fabs(d.z)});
}

constexpr Vec3 kFacing{0.0f, 0.0f, -1.0f};
constexpr Vec3 kSideways{1.0f, 0.0f, 0.0f}; // perpendicular to kFacing: normal weight 0

} // namespace

TEST_CASE("B2: a thin object in front of the sky takes a valid tap, not the sky") {
    UpsampleFixture fx;
    GBuffer g;
    // Pixel (8, 10): its nearest tap (10, 10) is sky. The only valid tap of its 3 x 3 neighbourhood is
    // (6, 10), on a face of the object that is turned away.
    g.set(8u, 10u, Vec3(0.2f, 0.1f, -0.2f), kSideways, 2.8f);
    g.set(6u, 10u, Vec3(0.4f, 0.3f, -0.1f), kFacing, 2.9f);
    // Pixel (24, 24): nothing but sky around it.
    g.set(24u, 24u, Vec3(-0.3f, 0.1f, 0.2f), kFacing, 3.2f);

    const auto full = fx.render(g, RasterGiResolution::Full);
    const auto quarter = fx.render(g, RasterGiResolution::Quarter);
    const Vec3 tap = full[10u * kSize + 6u];
    REQUIRE(luminance(tap) > 0.1f);
    INFO("tap " << luminance(tap) << ", pixel " << luminance(quarter[10u * kSize + 8u]));
    CHECK(difference(quarter[10u * kSize + 8u], tap) < 1e-5);
    CHECK(luminance(quarter[24u * kSize + 24u]) == 0.0f);
    CHECK(luminance(quarter[0]) == 0.0f); // sky
}

TEST_CASE("B2: when every tap is rejected, the most similar one is taken, not the nearest") {
    UpsampleFixture fx;
    GBuffer g;
    // Pixel (8, 10) of an object at depth 1. Nearest tap (10, 10): a wall at depth 3, turned away.
    // Tap (6, 10): the same object, whose curved surface turned too much for the bilateral weight.
    const float c = 0.35f;
    g.set(8u, 10u, Vec3(0.2f, 0.1f, -0.8f), kFacing, 1.0f);
    g.set(10u, 10u, Vec3(-0.7f, -0.6f, 0.9f), kSideways, 3.0f);
    g.set(6u, 10u, Vec3(0.4f, 0.3f, -0.8f), Vec3(std::sqrt(1.0f - c * c), 0.0f, -c), 1.02f);

    const auto full = fx.render(g, RasterGiResolution::Full);
    const auto quarter = fx.render(g, RasterGiResolution::Quarter);
    const Vec3 same = full[10u * kSize + 6u];
    const Vec3 wall = full[10u * kSize + 10u];
    REQUIRE(difference(same, wall) > 0.1);
    CHECK(difference(quarter[10u * kSize + 8u], same) < 1e-5);
}

TEST_CASE("B2: the reconstruction does not depend on the unit of length") {
    // Two surfaces, one 10 % behind the other, in a scene in metres then in units of 128 m: a power of two,
    // so that every normalized position is the same to the last bit.
    const auto scene = [](float unit) {
        GBuffer g;
        g.camera = g.camera * unit;
        for (uint32_t y = 0u; y < kSize; ++y) {
            for (uint32_t x = 0u; x < kSize; ++x) {
                const bool front = x < 15u;
                const float u = static_cast<float>(x) / 16.0f - 1.0f;
                const float v = static_cast<float>(y) / 16.0f - 1.0f;
                g.set(x, y, Vec3(u, v, front ? -0.75f : 0.75f) * unit, kFacing, (front ? 2.25f : 2.5f) * unit);
            }
        }
        return g;
    };
    constexpr float kUnit = 1.0f / 128.0f;
    UpsampleFixture metres(1.0f);
    UpsampleFixture large(kUnit);
    const auto full = metres.render(scene(1.0f), RasterGiResolution::Full);
    const auto fullLarge = large.render(scene(kUnit), RasterGiResolution::Full);
    const auto a = metres.render(scene(1.0f), RasterGiResolution::Quarter);
    const auto b = large.render(scene(kUnit), RasterGiResolution::Quarter);
    double sameFull = 0.0;
    double worst = 0.0;
    for (size_t i = 0u; i < a.size(); ++i) {
        sameFull = std::max(sameFull, difference(full[i], fullLarge[i]));
        worst = std::max(worst, difference(a[i], b[i]));
    }
    REQUIRE(sameFull < 1e-4); // the cache itself is the same
    CHECK(worst < 1e-4);
}

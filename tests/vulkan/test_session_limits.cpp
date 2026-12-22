// Copyright (c) 2026 CyNRC Contributors
// SPDX-License-Identifier: MIT
//
// Limits of a session: dispatches larger than maxComputeWorkGroupCount (B1), refused parameters (B4).

#include <doctest/doctest.h>

#include "../bad_space_params.hpp"
#include "cynnl/vk/compute_kernel.hpp"
#include "cynrc/core/cpu_session.hpp"
#include "cynrc/vk/session.hpp"
#include "cynrc/vk/shader_source.hpp"
#include "vk_test_harness.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstring>
#include <string>
#include <vector>

using namespace cynrc;
using namespace cynrc::vk;
using namespace cynrc::vk::test;

namespace {

NrcConfig limitsConfig() {
    NrcConfig cfg = NrcConfig::makePreset(NrcPreset::Lite, {-1.0f, -1.0f, -1.0f}, {1.0f, 1.0f, 1.0f});
    cfg.liteUseHashGrid = true;
    return cfg;
}

VkNrcCreateInfo limitsCreateInfo(const NrcConfig& cfg) {
    VkNrcCreateInfo vci{};
    vci.config = cfg;
    vci.maxQueries = 1024u;
    vci.maxTrainRecords = 1024u;
    vci.maxTrainVertices = 2048u;
    vci.maxRasterWidth = 64u;
    vci.maxRasterHeight = 64u;
    return vci;
}

std::vector<NrcQuery> limitsQueries(uint32_t count) {
    Rng rng(2468ull);
    std::vector<NrcQuery> out(count);
    for (uint32_t i = 0u; i < count; ++i) {
        NrcQuery& q = out[i];
        Vec3(rng.nextUniform(-0.9f, 0.9f), rng.nextUniform(-0.9f, 0.9f), rng.nextUniform(-0.9f, 0.9f)).storeTo(q.position);
        Vec3(0.0f, 0.0f, 1.0f).storeTo(q.viewDir);
        Vec3(0.7f, 0.6f, 0.5f).storeTo(q.diffuseAlbedo);
        q.pixelIndex = i;
    }
    return out;
}

// Two-vertex chains with a bootstrap: every kernel of the training resolution has work for each record.
void limitsTrainingData(uint32_t records, std::vector<NrcTrainRecord>& rec, std::vector<NrcTrainVertex>& vtx) {
    Rng rng(1357ull);
    rec.resize(records);
    vtx.resize(static_cast<size_t>(records) * 2u);
    for (uint32_t i = 0u; i < records; ++i) {
        for (uint32_t k = 0u; k < 2u; ++k) {
            NrcTrainVertex& v = vtx[i * 2u + k];
            Vec3(rng.nextUniform(-0.9f, 0.9f), rng.nextUniform(-0.9f, 0.9f), rng.nextUniform(-0.9f, 0.9f)).storeTo(v.position);
            Vec3(0.0f, 0.0f, 1.0f).storeTo(v.viewDir);
            Vec3(0.7f, 0.5f, 0.4f).storeTo(v.diffuseAlbedo);
            Vec3(0.6f, 0.35f, 0.2f).storeTo(v.directRadiance);
            Vec3(0.5f, 0.5f, 0.5f).storeTo(v.bounceThroughput);
        }
        rec[i] = NrcTrainRecord{i * 2u, 1u, i * 2u + 1u, kNrcRecordFlagHasBootstrap};
    }
}

// Lowers maxComputeWorkGroupCount[0] for CyNNL's folding rules while it lives.
struct GroupLimit {
    explicit GroupLimit(uint32_t maxGroupsX) { cynnl::vk::setMaxGroupCountXOverrideForTesting(maxGroupsX); }
    ~GroupLimit() { cynnl::vk::setMaxGroupCountXOverrideForTesting(0u); }
    GroupLimit(const GroupLimit&) = delete;
    GroupLimit& operator=(const GroupLimit&) = delete;
};

std::vector<uint32_t> programSpirv(const char* name) {
    if (hasEmbeddedSpirv()) {
        const auto w = embeddedSpirv(name);
        return {w.begin(), w.end()};
    }
#if defined(CYNRC_TEST_SPIRV_DIR)
    SpirvLibrary lib;
    if (lib.loadDirectory(CYNRC_TEST_SPIRV_DIR, /*requireAll=*/false).ok()) {
        const auto w = lib.spirv(name);
        return {w.begin(), w.end()};
    }
#endif
    return {};
}

} // namespace

TEST_CASE("B1: an indirect dispatch for one query per 4K pixel stays within 65,535 groups") {
    auto& h = VkTestHarness::shared();
    REQUIRE_MESSAGE(h.ok(), h.initError());

    const std::vector<uint32_t> spv = programSpirv("cynrc_indirect_dispatch");
    REQUIRE_FALSE(spv.empty());
    struct PC {
        uint32_t maxItems;
        uint32_t workgroupSize;
        uint32_t countOffsetU32;
        uint32_t dstOffsetU32;
        uint32_t maxGroupsX;
    };
    cynnl::vk::ComputeKernelDesc d{};
    d.spirv = spv;
    d.entryPoint = "mainBuildIndirectDispatch";
    d.storageBufferCount = 2u;
    d.pushConstantBytes = sizeof(PC);
    auto k = cynnl::vk::ComputeKernel::create(h.ctx(), d);
    REQUIRE_MESSAGE(k.ok(), k.status().message);
    cynnl::vk::DescriptorArena arena;
    if (!h.ctx().capabilities().supportsPushDescriptor) {
        arena = std::move(cynnl::vk::DescriptorArena::create(h.ctx()).value());
    }

    constexpr uint32_t kMaxGroups = 65535u; // the count Vulkan guarantees
    constexpr uint32_t k4k = 3840u * 2160u;
    for (const uint32_t count : {0u, 1u, 64u, 65u, kMaxGroups * 64u, kMaxGroups * 64u + 1u, k4k}) {
        auto countBuf = h.makeHostStorageBuffer(std::vector<uint32_t>{count, 0u, 0u, 0u});
        auto cmdBuf = h.makeHostStorageBuffer(std::vector<uint32_t>(4u, 0u));
        const std::array<cynnl::vk::BufferSlice, 2> bufs = {countBuf.slice(), cmdBuf.slice()};
        const PC pc{k4k, 64u, 0u, 0u, kMaxGroups};
        auto st = h.recordAndSubmit([&](VkCommandBuffer cmd) {
            auto s = k.value().bind(cmd, bufs, &pc, sizeof(pc), arena.valid() ? &arena : nullptr);
            k.value().dispatch(cmd, 1u);
            return s;
        });
        REQUIRE_MESSAGE(st.ok(), st.message);
        std::array<uint32_t, 3> g{};
        REQUIRE(cmdBuf.downloadHost(g.data(), sizeof(g)).ok());
        INFO("count=" << count << " groups=" << g[0] << "x" << g[1] << "x" << g[2]);
        CHECK(g[0] <= kMaxGroups);
        CHECK(g[1] <= kMaxGroups);
        CHECK(g[2] == 1u);
        CHECK(static_cast<uint64_t>(g[0]) * g[1] * 64u >= count);
        CHECK((count == 0u) == (g[0] == 0u));
    }
}

TEST_CASE("B1: folded dispatches reach every query, sample and training record") {
    auto& h = VkTestHarness::shared();
    REQUIRE_MESSAGE(h.ok(), h.initError());

    const NrcConfig cfg = limitsConfig();
    auto cpu = CpuNrcSession::create(cfg).value();
    std::vector<NrcTrainRecord> rec;
    std::vector<NrcTrainVertex> vtx;
    limitsTrainingData(900u, rec, vtx);
    (void)cpu.resolveAndTrain(rec, vtx, 4u);

    auto sess = VkNrcSession::create(h.ctx(), limitsCreateInfo(cfg)).value();
    REQUIRE(sess.uploadFromCpu(h.queue(), h.commandPool(), cpu).ok());

    constexpr uint32_t kN = 1000u; // 16 groups of 64
    const auto queries = limitsQueries(kN);
    REQUIRE(h.copyToDeviceBuffer(sess.queryBuffer(), queries));
    REQUIRE(h.copyToDeviceBuffer(sess.queryCountBuffer(), std::vector<uint32_t>{kN, 0u, 0u, 0u}));
    REQUIRE(h.copyToDeviceBuffer(sess.trainRecordBuffer(), rec));
    REQUIRE(h.copyToDeviceBuffer(sess.trainVertexBuffer(), vtx));
    REQUIRE(h.copyToDeviceBuffer(sess.trainRecordCountBuffer(), std::vector<uint32_t>{900u, 0u, 0u, 0u}));
    REQUIRE(h.copyToDeviceBuffer(sess.trainVertexCountBuffer(), std::vector<uint32_t>{1800u, 0u, 0u, 0u}));
    auto samples = h.makeHostStorageBuffer(queries);

    struct Out {
        std::vector<float> wavefront;
        std::vector<float> inlined;
        std::vector<float> targets; // sorted: the slots depend on the order of the threads
        uint32_t trainSamples = 0u;
    };
    const auto run = [&]() {
        Out o;
        auto fb = h.makeHostStorageBuffer(std::vector<float>(kN * 4u, 0.0f));
        auto inl = h.makeHostStorageBuffer(std::vector<float>(kN * 4u, 0.0f));
        auto st = h.recordAndSubmit([&](VkCommandBuffer cmd) -> Status {
            if (auto s = sess.recordResolveQueries(cmd, fb.slice(), kN); !s.ok()) return s;
            if (auto s = sess.recordInlineEval(cmd, samples.slice(), inl.slice(), kN); !s.ok()) return s;
            return sess.recordResolveTrainingOnly(cmd, /*allowBootstrap=*/true);
        });
        REQUIRE_MESSAGE(st.ok(), st.message);
        o.wavefront.resize(kN * 4u);
        o.inlined.resize(kN * 4u);
        REQUIRE(fb.downloadHost(o.wavefront.data(), o.wavefront.size() * sizeof(float)).ok());
        REQUIRE(inl.downloadHost(o.inlined.data(), o.inlined.size() * sizeof(float)).ok());
        o.trainSamples = h.readFromDeviceBuffer<uint32_t>(sess.resolvedTrainCountBuffer(), 1u).at(0);
        o.targets = h.readFromDeviceBuffer<float>(sess.resolvedTrainTargetsBuffer(),
                                                  static_cast<size_t>(o.trainSamples) * kNrcOutputDim);
        std::sort(o.targets.begin(), o.targets.end());
        return o;
    };

    const Out wide = run();
    REQUIRE(wide.trainSamples == 900u);
    Out folded;
    {
        const GroupLimit limit(3u); // 16 groups no longer fit along X
        folded = run();
    }
    CHECK(folded.trainSamples == wide.trainSamples);
    CHECK(folded.targets == wide.targets);
    uint32_t wrongWavefront = 0u;
    uint32_t wrongInline = 0u;
    for (uint32_t i = 0u; i < kN * 4u; ++i) {
        wrongWavefront += folded.wavefront[i] != wide.wavefront[i] ? 1u : 0u;
        wrongInline += folded.inlined[i] != wide.inlined[i] ? 1u : 0u;
    }
    CHECK(wrongWavefront == 0u);
    CHECK(wrongInline == 0u);
}

TEST_CASE("B4: a Vulkan session refuses invalid space parameters and keeps its own") {
    auto& h = VkTestHarness::shared();
    REQUIRE_MESSAGE(h.ok(), h.initError());
    auto sess = VkNrcSession::create(h.ctx(), limitsCreateInfo(limitsConfig())).value();
    const NrcSpaceParams good = sess.spaceParams();
    cynrc::test::forEachBadSpaceParams(good, [&](const std::string& name, const NrcSpaceParams& bad) {
        INFO(name);
        const Status st = sess.setSpaceParams(bad);
        CHECK(st.code == StatusCode::InvalidArgument);
        CHECK_FALSE(st.message.empty());
        CHECK(std::memcmp(&sess.spaceParams(), &good, sizeof(good)) == 0);
    });

    NrcSpaceParams moved = good;
    moved.aabbMin[0] -= 100.0f;
    moved.aabbMax[0] -= 100.0f;
    CHECK(sess.setSpaceParams(moved).ok());
    CHECK(std::memcmp(&sess.spaceParams(), &moved, sizeof(moved)) == 0);
}

TEST_CASE("B4: a raster size whose pixel count does not fit 32 bits is refused") {
    auto& h = VkTestHarness::shared();
    REQUIRE_MESSAGE(h.ok(), h.initError());
    VkNrcCreateInfo vci = limitsCreateInfo(limitsConfig());
    vci.maxRasterWidth = 65536u; // 65,536 x 65,537 = 65,536 modulo 2^32
    vci.maxRasterHeight = 65537u;
    const auto sess = VkNrcSession::create(h.ctx(), vci);
    REQUIRE_FALSE(sess.ok());
    CHECK(sess.status().code == StatusCode::InvalidArgument);
}

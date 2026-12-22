// Copyright (c) 2026 CyNRC Contributors
// SPDX-License-Identifier: MIT
//
// Limits of a session: dispatches larger than maxComputeWorkGroupCount (B1), refused parameters (B4), modes
// it is created without (O1).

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

TEST_CASE("O1: a session allocates the buffers of its modes only") {
    auto& h = VkTestHarness::shared();
    REQUIRE_MESSAGE(h.ok(), h.initError());
    const auto deviceBytes = [&](uint32_t modes, uint32_t width) {
        VkNrcCreateInfo vci{}; // default capacities: 262,144 queries, 1920 x 1080
        vci.config = limitsConfig();
        vci.modes = modes;
        vci.maxRasterWidth = width;
        const auto sess = VkNrcSession::create(h.ctx(), vci);
        REQUIRE_MESSAGE(sess.ok(), sess.status().message);
        CHECK(sess.value().modes() == modes);
        return sess.value().allocatedDeviceMemoryBytes();
    };
    CHECK(VkNrcCreateInfo{}.modes == kNrcModeAll);
    const uint64_t all = deviceBytes(kNrcModeAll, 1920u);
    const uint64_t none = deviceBytes(0u, 1920u);
    const uint64_t rasterBytes = 1920ull * 1080ull * (16u * 4u + 3u * 4u + 4u) + 16u; // inputs, outputs, slots, count
    const uint64_t queryBytes = 262144ull * (sizeof(NrcQuery) + 16u * 4u + 3u * 4u);
    MESSAGE("device memory: " << all << " bytes with every mode, " << none << " with none");
    CHECK(all - none == rasterBytes + queryBytes);
    CHECK(deviceBytes(kNrcModeQueries, 1920u) == none + queryBytes);
    CHECK(deviceBytes(kNrcModeRasterGi, 1920u) == none + rasterBytes);
    CHECK(deviceBytes(kNrcModeInlineEval, 1920u) == none);
    // The capacity of a mode left out is not used, so it is not checked either.
    CHECK(deviceBytes(0u, UINT32_MAX) == none);

    VkNrcCreateInfo unknown = limitsCreateInfo(limitsConfig());
    unknown.modes = 8u;
    CHECK(VkNrcSession::create(h.ctx(), unknown).status().code == StatusCode::InvalidArgument);
}

TEST_CASE("O1: each mode works alone, the others are refused, and training needs none") {
    auto& h = VkTestHarness::shared();
    REQUIRE_MESSAGE(h.ok(), h.initError());
    const NrcConfig cfg = limitsConfig();
    auto cpu = CpuNrcSession::create(cfg).value();
    std::vector<NrcTrainRecord> rec;
    std::vector<NrcTrainVertex> vtx;
    limitsTrainingData(256u, rec, vtx);
    (void)cpu.resolveAndTrain(rec, vtx, 4u);

    constexpr uint32_t kW = 16u;
    constexpr uint32_t kN = kW * kW;
    const auto queries = limitsQueries(kN);
    auto samples = h.makeHostStorageBuffer(queries);
    std::vector<float> posRough;
    std::vector<float> normalValid;
    std::vector<float> diffuseDepth;
    for (const NrcQuery& q : queries) {
        posRough.insert(posRough.end(), {q.position[0], q.position[1], q.position[2], 0.5f});
        normalValid.insert(normalValid.end(), {0.0f, 0.0f, 1.0f, 1.0f});
        diffuseDepth.insert(diffuseDepth.end(), {0.7f, 0.6f, 0.5f, 2.0f});
    }
    auto pr = h.makeHostStorageBuffer(posRough);
    auto nv = h.makeHostStorageBuffer(normalValid);
    auto dd = h.makeHostStorageBuffer(diffuseDepth);
    auto sp = h.makeHostStorageBuffer(std::vector<float>(kN * 4u, 0.0f));
    RasterGiInputs gbuf{};
    gbuf.gbufferPosRough = pr.slice();
    gbuf.gbufferNormalValid = nv.slice();
    gbuf.gbufferDiffuseDepth = dd.slice();
    gbuf.gbufferSpecular = sp.slice();
    gbuf.width = kW;
    gbuf.height = kW;

    std::vector<std::vector<float>> reference; // outputs of the session with every mode
    for (const uint32_t modes : {kNrcModeAll, kNrcModeQueries, kNrcModeInlineEval, kNrcModeRasterGi, 0u}) {
        CAPTURE(modes);
        VkNrcCreateInfo vci = limitsCreateInfo(cfg);
        vci.modes = modes;
        auto sess = VkNrcSession::create(h.ctx(), vci).value();
        REQUIRE(sess.uploadFromCpu(h.queue(), h.commandPool(), cpu).ok());
        CHECK(sess.queryBuffer().valid() == ((modes & kNrcModeQueries) != 0u));
        CHECK(sess.inlineWeights().valid);

        const auto record = [&](uint32_t mode, VkCommandBuffer cmd, cynnl::vk::BufferSlice out) -> Status {
            if (mode == kNrcModeQueries) return sess.recordResolveQueries(cmd, out, kN);
            if (mode == kNrcModeInlineEval) return sess.recordInlineEval(cmd, samples.slice(), out, kN);
            return sess.recordRasterGi(cmd, gbuf, out);
        };
        uint32_t slot = 0u;
        for (const uint32_t mode : {kNrcModeQueries, kNrcModeInlineEval, kNrcModeRasterGi}) {
            CAPTURE(mode);
            auto out = h.makeHostStorageBuffer(std::vector<float>(kN * 4u, 0.0f));
            if ((modes & mode) == 0u) {
                (void)h.recordAndSubmit([&](VkCommandBuffer cmd) -> Status {
                    const Status st = record(mode, cmd, out.slice());
                    CHECK(st.code == StatusCode::InvalidArgument);
                    CHECK(st.message.find("kNrcMode") != std::string::npos);
                    return Status::success();
                });
                ++slot;
                continue;
            }
            if (mode == kNrcModeQueries) {
                REQUIRE(h.copyToDeviceBuffer(sess.queryBuffer(), queries));
                REQUIRE(h.copyToDeviceBuffer(sess.queryCountBuffer(), std::vector<uint32_t>{kN, 0u, 0u, 0u}));
            }
            const auto st = h.recordAndSubmit([&](VkCommandBuffer cmd) { return record(mode, cmd, out.slice()); });
            REQUIRE_MESSAGE(st.ok(), st.message);
            std::vector<float> values(kN * 4u);
            REQUIRE(out.downloadHost(values.data(), values.size() * sizeof(float)).ok());
            if (modes == kNrcModeAll) {
                reference.push_back(values);
                CHECK(*std::max_element(values.begin(), values.end()) > 0.0f);
            } else {
                CHECK(values == reference.at(slot));
            }
            ++slot;
        }

        // A frame of online training, as a host that evaluates the cache in its own shaders records it.
        const uint64_t before = sess.readTotalTrainSteps(h.queue(), h.commandPool()).value();
        REQUIRE(h.recordAndSubmit([&](VkCommandBuffer cmd) {
                     sess.recordBeginFrame(cmd);
                     return Status::success();
                 }).ok());
        REQUIRE(h.copyToDeviceBuffer(sess.trainRecordBuffer(), rec));
        REQUIRE(h.copyToDeviceBuffer(sess.trainVertexBuffer(), vtx));
        REQUIRE(h.copyToDeviceBuffer(sess.trainRecordCountBuffer(), std::vector<uint32_t>{256u, 0u, 0u, 0u}));
        REQUIRE(h.copyToDeviceBuffer(sess.trainVertexCountBuffer(), std::vector<uint32_t>{512u, 0u, 0u, 0u}));
        REQUIRE(h.recordAndSubmit([&](VkCommandBuffer cmd) { return sess.recordTrain(cmd); }).ok());
        CHECK(sess.readTotalTrainSteps(h.queue(), h.commandPool()).value() == before + cfg.trainStepsPerFrame);
    }
}

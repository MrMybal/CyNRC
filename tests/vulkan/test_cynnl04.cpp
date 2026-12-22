// Copyright (c) 2026 CyNRC Contributors
// SPDX-License-Identifier: MIT
//
// CyNNL 0.4 integration (CyNRC 0.2): recorded transfers and reset, frozen weights, device addresses
// (NrcDeviceData + cynrcEvalInline from a host shader, FP16 and CoopVec), SPIR-V sources, backends and
// device memory. Run once as is, once with CYNRC_VK_FORCE_COMMON=1 (common path) and once with
// CYNRC_VK_SPIRV_FROM_DIR=1 (programs from files).

#include <doctest/doctest.h>

#include "cynnl/core/host_allocator.hpp"
#include "cynnl/core/types.hpp"
#include "cynnl/vk/compute_kernel.hpp"
#include "cynrc/core/cpu_session.hpp"
#include "cynrc/vk/session.hpp"
#include "cynrc/vk/shader_source.hpp"
#include "vk_test_harness.hpp"

#include "cynrc_test_device_data_eval_coopvec_spv.hpp"
#include "cynrc_test_device_data_eval_spv.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstring>
#include <string>
#include <vector>

using namespace cynrc;
using namespace cynrc::vk;
using namespace cynrc::vk::test;

#define TEST_TRY(expr)                             do {                                               if (auto _st = (expr); !_st.ok()) {                return _st;                                }                                          } while (false)

namespace {

NrcConfig testConfig() {
    return NrcConfig::makePreset(NrcPreset::Balanced, {-1.0f, -1.0f, -1.0f}, {1.0f, 1.0f, 1.0f});
}

VkNrcCreateInfo testCreateInfo(const NrcConfig& cfg) {
    VkNrcCreateInfo vci{};
    vci.config = cfg;
    vci.maxQueries = 256u;
    vci.maxTrainRecords = 128u;
    vci.maxTrainVertices = 512u;
    vci.maxRasterWidth = 32u;
    vci.maxRasterHeight = 32u;
    return vci;
}

std::vector<NrcTrainVertex> makeTrainVertices(uint32_t n, uint64_t seed) {
    std::vector<NrcTrainVertex> v(n);
    Rng rng(seed);
    for (uint32_t i = 0u; i < n; ++i) {
        Vec3(rng.nextUniform(-0.9f, 0.9f), rng.nextUniform(-0.9f, 0.9f), rng.nextUniform(-0.9f, 0.9f)).storeTo(v[i].position);
        Vec3(0.0f, 0.0f, 1.0f).storeTo(v[i].viewDir);
        Vec3(0.0f, 1.0f, 0.0f).storeTo(v[i].normal);
        Vec3(0.7f, 0.5f, 0.4f).storeTo(v[i].diffuseAlbedo);
        Vec3(0.6f, 0.35f, 0.2f).storeTo(v[i].directRadiance);
        v[i].roughness = 0.5f;
        v[i].flags = kNrcVertexFlagValid;
    }
    return v;
}

std::vector<NrcTrainRecord> makeTrainRecords(uint32_t n) {
    std::vector<NrcTrainRecord> r(n);
    for (uint32_t i = 0u; i < n; ++i) {
        r[i] = NrcTrainRecord{i, 1u, kInvalidIndex, 0u};
    }
    return r;
}

// A CPU session with non-trivial weights (3 training steps).
CpuNrcSession trainedCpuSession(const NrcConfig& cfg) {
    auto cpu = CpuNrcSession::create(cfg).value();
    (void)cpu.resolveAndTrain(makeTrainRecords(64u), makeTrainVertices(64u, 31415ull), 3u);
    return cpu;
}

std::vector<NrcQuery> makeQueries(uint32_t count, uint64_t seed) {
    Rng rng(seed);
    std::vector<NrcQuery> out(count);
    for (uint32_t i = 0u; i < count; ++i) {
        NrcQuery& q = out[i];
        Vec3(rng.nextUniform(-0.95f, 0.95f), rng.nextUniform(-0.95f, 0.95f), rng.nextUniform(-0.95f, 0.95f)).storeTo(q.position);
        normalize(Vec3{rng.nextUniform(-1.0f, 1.0f), rng.nextUniform(-1.0f, 1.0f), 0.5f}).storeTo(q.viewDir);
        normalize(Vec3{rng.nextUniform(-1.0f, 1.0f), 0.7f, rng.nextUniform(-1.0f, 1.0f)}).storeTo(q.normal);
        q.roughness = rng.nextUniform(0.05f, 1.0f);
        Vec3(rng.nextUniform(0.05f, 0.9f), rng.nextUniform(0.05f, 0.9f), rng.nextUniform(0.05f, 0.9f)).storeTo(q.diffuseAlbedo);
        Vec3(rng.nextUniform(0.0f, 0.25f), rng.nextUniform(0.0f, 0.25f), rng.nextUniform(0.0f, 0.25f)).storeTo(q.specularAlbedo);
        Vec3(1.0f, 1.0f, 1.0f).storeTo(q.throughput);
        q.pixelIndex = i;
        q.flags = kNrcQueryFlagValid;
    }
    return out;
}

// Largest |a - b| over the cache predictions of two CPU sessions (EMA weights).
float maxPredictionDiff(const CpuNrcSession& a, const CpuNrcSession& b, const std::vector<NrcQuery>& queries) {
    float maxErr = 0.0f;
    for (const auto& q : queries) {
        NrcSurfaceSample s{};
        s.position = Vec3(q.position);
        s.viewDir = Vec3(q.viewDir);
        s.normal = Vec3(q.normal);
        s.roughness = q.roughness;
        s.diffuseAlbedo = Vec3(q.diffuseAlbedo);
        s.specularAlbedo = Vec3(q.specularAlbedo);
        const Vec3 pa = a.querySurface(s, /*useEma=*/true);
        const Vec3 pb = b.querySurface(s, /*useEma=*/true);
        for (uint32_t c = 0u; c < 3u; ++c) {
            maxErr = std::max(maxErr, std::fabs(pa[c] - pb[c]));
        }
    }
    return maxErr;
}

// Host-visible, host-coherent staging the record* forms write into at record time.
struct MappedStaging {
    cynnl::vk::GpuBuffer buffer;
    void* mapped = nullptr;
    VkDevice device = VK_NULL_HANDLE;
    const VolkDeviceTable* table = nullptr;

    MappedStaging() = default;
    MappedStaging(const MappedStaging&) = delete;
    MappedStaging& operator=(const MappedStaging&) = delete;
    ~MappedStaging() {
        if (mapped != nullptr) table->vkUnmapMemory(device, buffer.memory());
    }
    [[nodiscard]] cynnl::vk::StagingRange range() const { return {buffer.slice(), mapped}; }
};

bool makeMappedStaging(const VkTestHarness& h, uint64_t bytes, MappedStaging& out) {
    auto r = cynnl::vk::GpuBuffer::create(h.ctx(), std::max<uint64_t>(16u, bytes),
                                          VK_BUFFER_USAGE_TRANSFER_SRC_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT,
                                          VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT);
    if (!r.ok()) return false;
    out.buffer = std::move(r.value());
    out.device = h.ctx().device();
    out.table = &h.ctx().table();
    return out.table->vkMapMemory(out.device, out.buffer.memory(), out.buffer.memoryOffset(), out.buffer.size(), 0u,
                                  &out.mapped) == VK_SUCCESS;
}

// Seeds the session's self-training buffers with n one-vertex chains.
void seedTrainingData(const VkTestHarness& h, const VkNrcSession& s, uint32_t n, uint64_t seed) {
    REQUIRE(h.copyToDeviceBuffer(s.trainVertexBuffer(), makeTrainVertices(n, seed)));
    REQUIRE(h.copyToDeviceBuffer(s.trainRecordBuffer(), makeTrainRecords(n)));
    const std::vector<uint32_t> count = {n, 0u, 0u, 0u};
    REQUIRE(h.copyToDeviceBuffer(s.trainRecordCountBuffer(), count));
    REQUIRE(h.copyToDeviceBuffer(s.trainVertexCountBuffer(), count));
}

std::vector<float> inlineEval(const VkTestHarness& h, VkNrcSession& s, const cynnl::vk::GpuBuffer& samples,
                              uint32_t n, bool coopVec) {
    auto out = h.makeEmptyHostStorageBuffer(n * 4u * sizeof(float));
    auto st = h.recordAndSubmit([&](VkCommandBuffer cmd) {
        return s.recordInlineEval(cmd, samples.slice(), out.slice(), n, coopVec);
    });
    REQUIRE_MESSAGE(st.ok(), st.message);
    std::vector<float> v(n * 4u, 0.0f);
    REQUIRE(out.downloadHost(v.data(), v.size() * sizeof(float)).ok());
    return v;
}

// SPIR-V of cynrc_indirect_dispatch, wherever this build keeps it (embedded or in the build's folder).
std::vector<uint32_t> spirvFirstProgram() {
    if (hasEmbeddedSpirv()) {
        const auto w = embeddedSpirv("cynrc_indirect_dispatch");
        return {w.begin(), w.end()};
    }
#if defined(CYNRC_TEST_SPIRV_DIR)
    SpirvLibrary lib;
    if (lib.loadDirectory(CYNRC_TEST_SPIRV_DIR, /*requireAll=*/false).ok()) {
        const auto w = lib.spirv("cynrc_indirect_dispatch");
        return {w.begin(), w.end()};
    }
#endif
    return {};
}

float maxAbsDiff(const std::vector<float>& a, const std::vector<float>& b) {
    REQUIRE(a.size() == b.size());
    float m = 0.0f;
    for (size_t i = 0; i < a.size(); ++i) {
        REQUIRE(std::isfinite(a[i]));
        REQUIRE(std::isfinite(b[i]));
        m = std::max(m, std::fabs(a[i] - b[i]));
    }
    return m;
}

} // namespace

TEST_CASE("CyNNL 0.4: recordUploadFromCpu / recordDownloadToCpu match the synchronous transfers") {
    auto& h = VkTestHarness::shared();
    REQUIRE_MESSAGE(h.ok(), h.initError());

    const NrcConfig cfg = testConfig();
    const CpuNrcSession cpu = trainedCpuSession(cfg);

    auto syncSess = VkNrcSession::create(h.ctx(), testCreateInfo(cfg)).value();
    auto recSess = VkNrcSession::create(h.ctx(), testCreateInfo(cfg)).value();
    REQUIRE(syncSess.uploadFromCpu(h.queue(), h.commandPool(), cpu).ok());

    REQUIRE(recSess.uploadStagingBytes() > 0u);
    REQUIRE(recSess.downloadStagingBytes() > 0u);
    MappedStaging up;
    REQUIRE(makeMappedStaging(h, recSess.uploadStagingBytes(), up));
    auto st = h.recordAndSubmit([&](VkCommandBuffer cmd) { return recSess.recordUploadFromCpu(cmd, cpu, up.range()); });
    REQUIRE_MESSAGE(st.ok(), st.message);
    CHECK(recSess.frameIndex() == cpu.frameIndex());

    // Downloads: synchronous one and recorded one + applyDownloadToCpu.
    auto fromSync = CpuNrcSession::create(cfg).value();
    REQUIRE(syncSess.downloadToCpu(h.queue(), h.commandPool(), fromSync).ok());

    auto down = h.makeEmptyHostStorageBuffer(recSess.downloadStagingBytes());
    st = h.recordAndSubmit([&](VkCommandBuffer cmd) { return recSess.recordDownloadToCpu(cmd, down.slice()); });
    REQUIRE_MESSAGE(st.ok(), st.message);
    std::vector<std::byte> bytes(recSess.downloadStagingBytes());
    REQUIRE(down.downloadHost(bytes.data(), bytes.size()).ok());
    auto fromRecorded = CpuNrcSession::create(cfg).value();
    REQUIRE(recSess.applyDownloadToCpu(bytes.data(), bytes.size(), fromRecorded).ok());

    const auto queries = makeQueries(64u, 404ull);
    const float recVsSync = maxPredictionDiff(fromRecorded, fromSync, queries);
    const float recVsCpu = maxPredictionDiff(fromRecorded, cpu, queries);
    INFO("recorded vs synchronous=" << recVsSync << " recorded vs source=" << recVsCpu);
    CHECK(recVsSync == 0.0f);
    CHECK(recVsCpu < 1e-4f);

    // A staging range that is too small is refused, nothing is recorded.
    MappedStaging small;
    REQUIRE(makeMappedStaging(h, 16u, small));
    st = h.recordAndSubmit([&](VkCommandBuffer cmd) { return recSess.recordUploadFromCpu(cmd, cpu, small.range()); });
    CHECK_FALSE(st.ok());
}

TEST_CASE("CyNNL 0.4: recordResetCache matches resetCache and needs no queue") {
    auto& h = VkTestHarness::shared();
    REQUIRE_MESSAGE(h.ok(), h.initError());

    const NrcConfig cfg = testConfig();
    const CpuNrcSession cpu = trainedCpuSession(cfg);
    constexpr uint64_t kSeed = 4242ull;

    auto syncSess = VkNrcSession::create(h.ctx(), testCreateInfo(cfg)).value();
    auto recSess = VkNrcSession::create(h.ctx(), testCreateInfo(cfg)).value();
    REQUIRE(syncSess.uploadFromCpu(h.queue(), h.commandPool(), cpu).ok());
    REQUIRE(recSess.uploadFromCpu(h.queue(), h.commandPool(), cpu).ok());
    REQUIRE(syncSess.resetCache(h.queue(), h.commandPool(), kSeed).ok());

    MappedStaging stg;
    REQUIRE(makeMappedStaging(h, recSess.uploadStagingBytes(), stg));
    auto tsBuf = h.makeEmptyHostStorageBuffer(cynnl::vk::VkNetwork::kTrainStateBytes);
    auto st = h.recordAndSubmit([&](VkCommandBuffer cmd) -> cynnl::Status {
        TEST_TRY(recSess.recordResetCache(cmd, stg.range(), kSeed));
        return recSess.recordTrainStateReadback(cmd, tsBuf.slice());
    });
    REQUIRE_MESSAGE(st.ok(), st.message);
    CHECK(recSess.frameIndex() == 0ull);
    CHECK(recSess.config().seed == kSeed);

    std::array<std::byte, cynnl::vk::VkNetwork::kTrainStateBytes> raw{};
    REQUIRE(tsBuf.downloadHost(raw.data(), raw.size()).ok());
    auto state = cynnl::vk::VkNetwork::decodeTrainState(raw.data(), raw.size());
    REQUIRE(state.ok());
    CHECK(state.value().mlpStep == 0ull);
    CHECK(state.value().encodingStep == 0ull);

    auto a = CpuNrcSession::create(cfg).value();
    auto b = CpuNrcSession::create(cfg).value();
    REQUIRE(syncSess.downloadToCpu(h.queue(), h.commandPool(), a).ok());
    REQUIRE(recSess.downloadToCpu(h.queue(), h.commandPool(), b).ok());
    NrcConfig refCfg = cfg;
    refCfg.seed = kSeed;
    const auto fresh = CpuNrcSession::create(refCfg).value();
    const auto queries = makeQueries(64u, 99ull);
    CHECK(maxPredictionDiff(a, b, queries) == 0.0f);
    CHECK(maxPredictionDiff(b, fresh, queries) < 1e-4f);
}

TEST_CASE("CyNNL 0.4: setWeightsFrozen keeps the cache bit-identical frame after frame") {
    auto& h = VkTestHarness::shared();
    REQUIRE_MESSAGE(h.ok(), h.initError());

    NrcConfig cfg = testConfig();
    cfg.trainStepsPerFrame = 2u;
    const CpuNrcSession cpu = trainedCpuSession(cfg);
    auto sess = VkNrcSession::create(h.ctx(), testCreateInfo(cfg)).value();
    REQUIRE(sess.uploadFromCpu(h.queue(), h.commandPool(), cpu).ok());

    constexpr uint32_t kN = 128u;
    auto samples = h.makeHostStorageBuffer(makeQueries(kN, 777ull));
    const auto before = inlineEval(h, sess, samples, kN, /*coopVec=*/false);
    const auto stepsBefore = sess.readTotalTrainSteps(h.queue(), h.commandPool()).value();
    const uint64_t frameBefore = sess.frameIndex();

    sess.setWeightsFrozen(true);
    CHECK(sess.weightsFrozen());
    for (int f = 0; f < 3; ++f) {
        seedTrainingData(h, sess, 64u, 1000ull + static_cast<uint64_t>(f));
        auto st = h.recordAndSubmit([&](VkCommandBuffer cmd) { return sess.recordTrain(cmd); });
        REQUIRE_MESSAGE(st.ok(), st.message);
    }
    CHECK(sess.readTotalTrainSteps(h.queue(), h.commandPool()).value() == stepsBefore);
    CHECK(sess.frameIndex() == frameBefore);
    const auto frozen = inlineEval(h, sess, samples, kN, /*coopVec=*/false);
    CHECK(maxAbsDiff(before, frozen) == 0.0f);

    // Thawed: the same frame trains again.
    sess.setWeightsFrozen(false);
    seedTrainingData(h, sess, 64u, 2000ull);
    auto st = h.recordAndSubmit([&](VkCommandBuffer cmd) { return sess.recordTrain(cmd); });
    REQUIRE_MESSAGE(st.ok(), st.message);
    CHECK(sess.readTotalTrainSteps(h.queue(), h.commandPool()).value() > stepsBefore);
    const auto thawed = inlineEval(h, sess, samples, kN, /*coopVec=*/false);
    CHECK(maxAbsDiff(before, thawed) > 0.0f);
}

TEST_CASE("CyNNL 0.4: NrcDeviceData + cynrcEvalInline by device address (FP16 and CoopVec) match recordInlineEval") {
    auto& h = VkTestHarness::shared();
    REQUIRE_MESSAGE(h.ok(), h.initError());
    const auto& caps = h.ctx().capabilities();

    const NrcConfig cfg = testConfig();
    {
        auto plain = VkNrcSession::create(h.ctx(), testCreateInfo(cfg)).value();
        CHECK_FALSE(plain.deviceAddressBuffersEnabled());
        CHECK_FALSE(plain.deviceData(true).ok());
        CHECK(plain.deviceDataAddress() == 0u);
    }
    if (!(caps.supportsBufferDeviceAddress && caps.supportsInt64)) {
        MESSAGE("bufferDeviceAddress or shaderInt64 unavailable: device-address path not exercised");
        VkNrcCreateInfo vci = testCreateInfo(cfg);
        vci.deviceAddressBuffers = true;
        CHECK_FALSE(VkNrcSession::create(h.ctx(), vci).ok());
        return;
    }

    const CpuNrcSession cpu = trainedCpuSession(cfg);
    VkNrcCreateInfo vci = testCreateInfo(cfg);
    vci.deviceAddressBuffers = true;
    auto sessRes = VkNrcSession::create(h.ctx(), vci);
    REQUIRE_MESSAGE(sessRes.ok(), sessRes.status().message);
    auto sess = std::move(sessRes.value());
    REQUIRE(sess.deviceAddressBuffersEnabled());
    REQUIRE(sess.uploadFromCpu(h.queue(), h.commandPool(), cpu).ok());
    REQUIRE(sess.deviceDataAddress() != 0u);

    // The block mirrors the session's buffers.
    auto dd = sess.deviceData(/*useEma=*/true);
    REQUIRE(dd.ok());
    CHECK(dd.value().queries == sess.queryBuffer().address);
    CHECK(dd.value().queryCount == sess.queryCountBuffer().address);
    CHECK(dd.value().trainRecords == sess.trainRecordBuffer().address);
    CHECK(dd.value().trainVertices == sess.trainVertexBuffer().address);
    CHECK(dd.value().maxQueries == vci.maxQueries);
    CHECK(dd.value().network.mlpFp16 != 0u);

    constexpr uint32_t kN = 128u;
    const auto queries = makeQueries(kN, 5150ull);
    auto samples = h.makeHostStorageBuffer(queries);

    struct PC {
        uint64_t deviceData;
        uint32_t sampleCount;
        uint32_t mode;
    };
    static_assert(sizeof(PC) == 16u);

    auto runKernel = [&](std::span<const uint32_t> spv, uint32_t mode, std::vector<float>& out,
                         std::vector<std::byte>* block) -> cynnl::Status {
        cynnl::vk::ComputeKernelDesc d{};
        d.spirv = spv;
        d.entryPoint = "mainDeviceDataEval";
        d.storageBufferCount = 2u;
        d.pushConstantBytes = sizeof(PC);
        auto k = cynnl::vk::ComputeKernel::create(h.ctx(), d);
        if (!k.ok()) return k.status();
        cynnl::vk::DescriptorArena arena;
        if (!caps.supportsPushDescriptor) {
            auto a = cynnl::vk::DescriptorArena::create(h.ctx());
            if (!a.ok()) return a.status();
            arena = std::move(a.value());
        }
        auto outBuf = h.makeEmptyHostStorageBuffer(kN * 4u * sizeof(float));
        auto blockBuf = h.makeEmptyHostStorageBuffer(sizeof(NrcDeviceData));
        PC pc{sess.deviceDataAddress(), kN, mode};
        const std::array<cynnl::vk::BufferSlice, 2> bufs = {samples.slice(), outBuf.slice()};
        auto st = h.recordAndSubmit([&](VkCommandBuffer cmd) -> cynnl::Status {
            sess.recordBeginFrame(cmd); // writes the block; makes it and the counters visible to every stage
            TEST_TRY(k.value().bind(cmd, bufs, &pc, sizeof(pc), arena.valid() ? &arena : nullptr));
            k.value().dispatchLinear(cmd, (kN + 63u) / 64u);
            const VkBufferCopy cp{sess.deviceDataBuffer().offset, 0u, sizeof(NrcDeviceData)};
            h.ctx().table().vkCmdCopyBuffer(cmd, sess.deviceDataBuffer().buffer, blockBuf.handle(), 1u, &cp);
            return cynnl::Status::success();
        });
        if (!st.ok()) return st;
        out.assign(kN * 4u, 0.0f);
        TEST_TRY(outBuf.downloadHost(out.data(), out.size() * sizeof(float)));
        if (block != nullptr) {
            block->resize(sizeof(NrcDeviceData));
            TEST_TRY(blockBuf.downloadHost(block->data(), block->size()));
        }
        return cynnl::Status::success();
    };

    // FP16 host shader: evaluation + appends through the block.
    const auto refFp16 = inlineEval(h, sess, samples, kN, /*coopVec=*/false);
    std::vector<float> fp16;
    std::vector<std::byte> block;
    auto st = runKernel(cynrc::test::shaders::getCynrcTestDeviceDataEvalSpv(), 1u, fp16, &block);
    REQUIRE_MESSAGE(st.ok(), st.message);
    const float errFp16 = maxAbsDiff(fp16, refFp16);
    INFO("device-address FP16 vs recordInlineEval=" << errFp16);
    CHECK(errFp16 < 1e-5f);
    CHECK(std::memcmp(block.data(), &dd.value(), sizeof(NrcDeviceData)) == 0);

    const auto qCount = h.readFromDeviceBuffer<uint32_t>(sess.queryCountBuffer(), 1u);
    const auto rCount = h.readFromDeviceBuffer<uint32_t>(sess.trainRecordCountBuffer(), 1u);
    const auto vCount = h.readFromDeviceBuffer<uint32_t>(sess.trainVertexCountBuffer(), 1u);
    REQUIRE(qCount.size() == 1u);
    CHECK(qCount[0] == kN);
    CHECK(rCount[0] == kN);
    CHECK(vCount[0] == kN);
    auto appended = h.readFromDeviceBuffer<NrcQuery>(sess.queryBuffer(), kN);
    std::sort(appended.begin(), appended.end(),
              [](const NrcQuery& a, const NrcQuery& b) { return a.pixelIndex < b.pixelIndex; });
    for (uint32_t i = 0u; i < kN; ++i) {
        CHECK(std::memcmp(&appended[i], &queries[i], sizeof(NrcQuery)) == 0);
    }

    // CoopVec host shader (Cyveyl's CYVEYL_COOPVEC build), same call.
    if (sess.supportsInlineCoopVec()) {
        const auto refCoop = inlineEval(h, sess, samples, kN, /*coopVec=*/true);
        std::vector<float> coop;
        st = runKernel(cynrc::test::shaders::getCynrcTestDeviceDataEvalCoopvecSpv(), 0u, coop, nullptr);
        REQUIRE_MESSAGE(st.ok(), st.message);
        const float errCoop = maxAbsDiff(coop, refCoop);
        const float coopVsFp16 = maxAbsDiff(coop, refFp16);
        INFO("device-address CoopVec vs recordInlineEval=" << errCoop << " vs FP16=" << coopVsFp16);
        CHECK(errCoop < 1e-5f);
        CHECK(coopVsFp16 < 5e-3f);
    } else {
        MESSAGE("CoopVec inline path unavailable (device or forced common path): CoopVec host shader skipped");
    }
}

TEST_CASE("CyNNL 0.4: SpirvLibrary serves CyNRC's programs from files; lookup order") {
    auto& h = VkTestHarness::shared();
    REQUIRE_MESSAGE(h.ok(), h.initError());

    const auto programs = spirvPrograms();
    REQUIRE(programs.size() == 10u);
    for (const auto& p : programs) {
        CHECK(std::string_view(p.name).starts_with("cynrc_"));
    }
    CHECK(findSpirvProgram("cynrc_inline_eval_coopvec") != nullptr);
    CHECK(findSpirvProgram("cynnl_mlp_infer") == nullptr);

    SpirvLibrary lib;
#if defined(CYNRC_TEST_SPIRV_DIR)
    auto n = lib.loadDirectory(CYNRC_TEST_SPIRV_DIR, /*requireAll=*/true);
    REQUIRE_MESSAGE(n.ok(), n.status().message);
    CHECK(n.value() == programs.size());
    CHECK(lib.size() == programs.size());
#endif
    CHECK_FALSE(lib.add("cynnl_mlp_infer", lib.spirv("cynrc_prepare_queries")).ok());
    const std::array<uint32_t, 2> junk = {0xDEADBEEFu, 0u};
    CHECK_FALSE(lib.add("cynrc_prepare_queries", junk).ok());
    CHECK(lib.spirv("cynrc_unknown").empty());
    if (hasEmbeddedSpirv()) {
        const auto embedded = embeddedSpirv("cynrc_prepare_queries");
        const auto loaded = lib.spirv("cynrc_prepare_queries");
        REQUIRE(embedded.size() == loaded.size());
        CHECK(std::equal(embedded.begin(), embedded.end(), loaded.begin()));
    }

    const NrcConfig cfg = testConfig();
    VkNrcCreateInfo vci = testCreateInfo(cfg);
    vci.shaderSource = &lib;
    auto fromLib = VkNrcSession::create(h.ctx(), vci);
    REQUIRE_MESSAGE(fromLib.ok(), fromLib.status().message);

    // A context without any CyNRC source: works only when cynrc_vk embeds its programs.
    cynnl::vk::ExternalVkContext bare = h.externalContext();
    bare.shaderSource = nullptr;
    auto bareCtx = cynnl::vk::VkContext::create(bare);
    REQUIRE(bareCtx.ok());
    auto fromNothing = VkNrcSession::create(bareCtx.value(), testCreateInfo(cfg));
    CHECK(fromNothing.ok() == hasEmbeddedSpirv());
}

TEST_CASE("CyNNL 0.4: backends, forced common path and device memory") {
    auto& h = VkTestHarness::shared();
    REQUIRE_MESSAGE(h.ok(), h.initError());

    const NrcConfig cfg = testConfig();
    auto sess = VkNrcSession::create(h.ctx(), testCreateInfo(cfg)).value();
    const cynnl::ExecutionBackend infer = sess.activeInferBackend();
    const cynnl::ExecutionBackend train = sess.activeTrainBackend();
    const std::string backends = std::string("infer=") + cynnl::executionBackendName(infer) +
                                 " train=" + cynnl::executionBackendName(train) +
                                 " inlineCoopVec=" + (sess.supportsInlineCoopVec() ? "yes" : "no") +
                                 " forcedCommon=" + (h.forcedCommonPath() ? "yes" : "no");
    MESSAGE(backends);
    CHECK(infer != cynnl::ExecutionBackend::Auto);
    CHECK(infer != cynnl::ExecutionBackend::CpuRef);
    if (h.forcedCommonPath()) {
        CHECK_FALSE(sess.supportsInlineCoopVec());
        CHECK(infer != cynnl::ExecutionBackend::GpuCoopVec);
        CHECK(infer != cynnl::ExecutionBackend::GpuCoopMat);
        CHECK(train != cynnl::ExecutionBackend::GpuCoopVec);
        CHECK(train != cynnl::ExecutionBackend::GpuCoopMat);
    }

    const uint64_t total = sess.allocatedDeviceMemoryBytes();
    const uint64_t net = sess.network().allocatedDeviceMemoryBytes();
    CHECK(net > 0u);
    CHECK(total > net);

    // Sessions and SPIR-V libraries return their device and host memory (CyNNL's host allocator).
    const uint64_t before = h.ctx().deviceMemoryStats().allocatedBytes;
    const cynnl::HostMemoryStats hostBefore = cynnl::hostMemoryStats();
    {
        auto extra = VkNrcSession::create(h.ctx(), testCreateInfo(cfg)).value();
        CHECK(h.ctx().deviceMemoryStats().allocatedBytes > before);
        SpirvLibrary lib;
        REQUIRE(lib.add("cynrc_indirect_dispatch", spirvFirstProgram()).ok());
        const cynnl::HostMemoryStats hostDuring = cynnl::hostMemoryStats();
        CHECK(hostDuring.allocatedBytes > hostBefore.allocatedBytes);
        CHECK(hostDuring.totalAllocations > hostBefore.totalAllocations);
    }
    CHECK(h.ctx().deviceMemoryStats().allocatedBytes == before);
    CHECK(cynnl::hostMemoryStats().allocatedBytes == hostBefore.allocatedBytes);
    CHECK(cynnl::hostMemoryStats().allocationCount == hostBefore.allocationCount);
}

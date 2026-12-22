// Copyright (c) 2026 CyNRC Contributors
// SPDX-License-Identifier: MIT
//
// B3: every record* function may be called several times in one command buffer. A missing barrier rarely shows
// in the results of a given GPU, so the commands themselves are checked: a context whose Vulkan functions are
// wrapped (ExternalVkContext::getInstanceProcAddr) follows the dispatches, the transfers and the barriers.

#include <doctest/doctest.h>

#include "cynrc/core/cpu_session.hpp"
#include "cynrc/vk/session.hpp"
#include "vk_test_harness.hpp"

#include <cstring>
#include <string>
#include <vector>

using namespace cynrc;
using namespace cynrc::vk;
using namespace cynrc::vk::test;

namespace {

// Stages that wait for the last dispatch / the last transfer of the command buffer. Earlier commands went
// through the same barriers and more, so the last one is enough.
struct CommandSpy {
    PFN_vkGetInstanceProcAddr instanceProc = nullptr;
    PFN_vkGetDeviceProcAddr deviceProc = nullptr;
    PFN_vkCmdDispatch dispatch = nullptr;
    PFN_vkCmdDispatchIndirect dispatchIndirect = nullptr;
    PFN_vkCmdFillBuffer fill = nullptr;
    PFN_vkCmdUpdateBuffer update = nullptr;
    PFN_vkCmdCopyBuffer copy = nullptr;
    PFN_vkCmdPipelineBarrier2 barrier = nullptr;

    VkPipelineStageFlags2 afterDispatch = ~0ull;
    VkPipelineStageFlags2 afterTransfer = ~0ull;
    uint32_t dispatches = 0u;
    uint32_t transfers = 0u;
    uint32_t transfersTooEarly = 0u;  // may run while an earlier dispatch still does
    uint32_t dispatchesTooEarly = 0u; // may run while an earlier transfer still does

    void begin() {
        afterDispatch = afterTransfer = ~0ull;
        dispatches = transfers = transfersTooEarly = dispatchesTooEarly = 0u;
    }
    void onDispatch(bool indirect) {
        const VkPipelineStageFlags2 needed =
            VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT | (indirect ? VK_PIPELINE_STAGE_2_DRAW_INDIRECT_BIT : 0ull);
        ++dispatches;
        dispatchesTooEarly += (afterTransfer & needed) == needed ? 0u : 1u;
        afterDispatch = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT;
    }
    void onTransfer() {
        ++transfers;
        transfersTooEarly += (afterDispatch & VK_PIPELINE_STAGE_2_TRANSFER_BIT) != 0u ? 0u : 1u;
        afterTransfer = VK_PIPELINE_STAGE_2_TRANSFER_BIT;
    }
    void onBarrier(VkPipelineStageFlags2 src, VkPipelineStageFlags2 dst) {
        const auto all = [](VkPipelineStageFlags2 s) {
            return (s & VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT) != 0u ? ~0ull : s;
        };
        for (auto* reached : {&afterDispatch, &afterTransfer}) {
            if ((*reached & all(src)) != 0u) {
                *reached |= all(dst);
            }
        }
    }
};
CommandSpy gSpy;

VKAPI_ATTR void VKAPI_CALL spyDispatch(VkCommandBuffer cmd, uint32_t x, uint32_t y, uint32_t z) {
    gSpy.onDispatch(false);
    gSpy.dispatch(cmd, x, y, z);
}
VKAPI_ATTR void VKAPI_CALL spyDispatchIndirect(VkCommandBuffer cmd, VkBuffer buffer, VkDeviceSize offset) {
    gSpy.onDispatch(true);
    gSpy.dispatchIndirect(cmd, buffer, offset);
}
VKAPI_ATTR void VKAPI_CALL spyFill(VkCommandBuffer cmd, VkBuffer dst, VkDeviceSize offset, VkDeviceSize size,
                                   uint32_t data) {
    gSpy.onTransfer();
    gSpy.fill(cmd, dst, offset, size, data);
}
VKAPI_ATTR void VKAPI_CALL spyUpdate(VkCommandBuffer cmd, VkBuffer dst, VkDeviceSize offset, VkDeviceSize size,
                                     const void* data) {
    gSpy.onTransfer();
    gSpy.update(cmd, dst, offset, size, data);
}
VKAPI_ATTR void VKAPI_CALL spyCopy(VkCommandBuffer cmd, VkBuffer src, VkBuffer dst, uint32_t count,
                                   const VkBufferCopy* regions) {
    gSpy.onTransfer();
    gSpy.copy(cmd, src, dst, count, regions);
}
VKAPI_ATTR void VKAPI_CALL spyBarrier(VkCommandBuffer cmd, const VkDependencyInfo* info) {
    for (uint32_t i = 0u; i < info->memoryBarrierCount; ++i) {
        gSpy.onBarrier(info->pMemoryBarriers[i].srcStageMask, info->pMemoryBarriers[i].dstStageMask);
    }
    gSpy.barrier(cmd, info);
}

template <typename Pfn>
bool wrap(const char* name, const char* wanted, PFN_vkVoidFunction& f, Pfn& real, Pfn spy) {
    if (f == nullptr || std::strcmp(name, wanted) != 0) {
        return false;
    }
    real = reinterpret_cast<Pfn>(f);
    f = reinterpret_cast<PFN_vkVoidFunction>(spy);
    return true;
}

VKAPI_ATTR PFN_vkVoidFunction VKAPI_CALL spyDeviceProc(VkDevice device, const char* name) {
    PFN_vkVoidFunction f = gSpy.deviceProc(device, name);
    (void)(wrap(name, "vkCmdDispatch", f, gSpy.dispatch, &spyDispatch) ||
           wrap(name, "vkCmdDispatchIndirect", f, gSpy.dispatchIndirect, &spyDispatchIndirect) ||
           wrap(name, "vkCmdFillBuffer", f, gSpy.fill, &spyFill) ||
           wrap(name, "vkCmdUpdateBuffer", f, gSpy.update, &spyUpdate) ||
           wrap(name, "vkCmdCopyBuffer", f, gSpy.copy, &spyCopy) ||
           wrap(name, "vkCmdPipelineBarrier2", f, gSpy.barrier, &spyBarrier));
    return f;
}
VKAPI_ATTR PFN_vkVoidFunction VKAPI_CALL spyInstanceProc(VkInstance instance, const char* name) {
    PFN_vkVoidFunction f = gSpy.instanceProc(instance, name);
    (void)wrap(name, "vkGetDeviceProcAddr", f, gSpy.deviceProc, &spyDeviceProc);
    return f;
}

// A context on the harness's device whose commands go through gSpy. The loader of the process is put back
// right away: a context keeps the functions it was created with.
cynnl::vk::VkContext spiedContext(VkTestHarness& h) {
    cynnl::vk::ExternalVkContext ext = h.externalContext();
    REQUIRE(ext.getInstanceProcAddr != nullptr);
    gSpy = CommandSpy{};
    gSpy.instanceProc = ext.getInstanceProcAddr;
    ext.getInstanceProcAddr = &spyInstanceProc;
    auto spied = cynnl::vk::VkContext::create(ext);
    auto restored = cynnl::vk::VkContext::create(h.externalContext());
    REQUIRE(spied.ok());
    REQUIRE(restored.ok());
    REQUIRE(gSpy.fill != nullptr);
    REQUIRE(gSpy.barrier != nullptr);
    REQUIRE(restored.value().table().vkCmdFillBuffer != &spyFill);
    return spied.value();
}

constexpr uint32_t kCount = 512u;

} // namespace

TEST_CASE("B3: recording a pass twice in one command buffer orders its transfers and its dispatches") {
    auto& h = VkTestHarness::shared();
    REQUIRE_MESSAGE(h.ok(), h.initError());
    const auto ctx = spiedContext(h);

    VkNrcCreateInfo vci{};
    vci.config = NrcConfig::makePreset(NrcPreset::Lite, Vec3(-1.0f), Vec3(1.0f));
    vci.config.trainBatchSize = 256u;
    vci.maxQueries = kCount;
    vci.maxTrainRecords = kCount;
    vci.maxTrainVertices = kCount;
    vci.maxRasterWidth = 16u;
    vci.maxRasterHeight = 16u;
    auto s = VkNrcSession::create(ctx, vci).value();
    REQUIRE(s.resetCache(h.queue(), h.commandPool()).ok());

    Rng rng(3ull);
    std::vector<NrcTrainRecord> rec(kCount);
    std::vector<NrcTrainVertex> vtx(kCount);
    for (uint32_t i = 0u; i < kCount; ++i) {
        Vec3(rng.nextUniform(-1.0f, 1.0f), rng.nextUniform(-1.0f, 1.0f), rng.nextUniform(-1.0f, 1.0f))
            .storeTo(vtx[i].position);
        Vec3(0.7f).storeTo(vtx[i].diffuseAlbedo);
        Vec3(0.5f).storeTo(vtx[i].directRadiance);
        rec[i] = NrcTrainRecord{i, 1u, kInvalidIndex, 0u};
    }
    const std::vector<uint32_t> count{kCount, 0u, 0u, 0u};
    REQUIRE(h.copyToDeviceBuffer(s.trainRecordBuffer(), rec));
    REQUIRE(h.copyToDeviceBuffer(s.trainVertexBuffer(), vtx));
    REQUIRE(h.copyToDeviceBuffer(s.trainRecordCountBuffer(), count));
    REQUIRE(h.copyToDeviceBuffer(s.trainVertexCountBuffer(), count));

    const std::vector<float> gbuffer(16u * 16u * 4u, 0.5f);
    auto g0 = h.makeHostStorageBuffer(gbuffer);
    auto g1 = h.makeHostStorageBuffer(gbuffer);
    auto g2 = h.makeHostStorageBuffer(gbuffer);
    auto g3 = h.makeHostStorageBuffer(gbuffer);
    auto image = h.makeEmptyHostStorageBuffer(16u * 16u * 4u * sizeof(float));
    auto samples = h.makeHostStorageBuffer(std::vector<NrcQuery>(16u));
    auto values = h.makeEmptyHostStorageBuffer(16u * 4u * sizeof(float));
    RasterGiInputs in{};
    in.gbufferPosRough = g0.slice();
    in.gbufferNormalValid = g1.slice();
    in.gbufferDiffuseDepth = g2.slice();
    in.gbufferSpecular = g3.slice();
    in.width = 16u;
    in.height = 16u;
    in.resolution = RasterGiResolution::Half;

    const auto twice = [&](const std::string& what, auto&& record) {
        INFO(what);
        const auto st = h.recordAndSubmit([&](VkCommandBuffer cmd) {
            gSpy.begin();
            auto r = record(cmd);
            return r.ok() ? record(cmd) : r;
        });
        REQUIRE_MESSAGE(st.ok(), st.message);
        CHECK(gSpy.dispatches > 0u);
        CHECK(gSpy.transfersTooEarly == 0u);
        CHECK(gSpy.dispatchesTooEarly == 0u);
    };
    const auto resolvedSamples = [&] { return h.readFromDeviceBuffer<uint32_t>(s.resolvedTrainCountBuffer(), 1u)[0]; };

    twice("recordResolveTrainingOnly", [&](VkCommandBuffer cmd) { return s.recordResolveTrainingOnly(cmd, true); });
    CHECK(gSpy.transfers >= 4u);
    CHECK(resolvedSamples() == kCount); // the second resolution starts from 0
    twice("recordTrain", [&](VkCommandBuffer cmd) { return s.recordTrain(cmd, 2u); });
    CHECK(resolvedSamples() == kCount);
    CHECK(s.readTotalTrainSteps(h.queue(), h.commandPool()).value() == 4u);
    REQUIRE(s.notifySceneChange().ok());
    twice("recordTrain, reacting", [&](VkCommandBuffer cmd) { return s.recordTrain(cmd); });
    twice("recordResolveQueries", [&](VkCommandBuffer cmd) { return s.recordResolveQueries(cmd, image.slice(), 256u); });
    twice("recordRasterGi", [&](VkCommandBuffer cmd) { return s.recordRasterGi(cmd, in, image.slice()); });
    twice("recordInlineEval", [&](VkCommandBuffer cmd) {
        return s.recordInlineEval(cmd, samples.slice(), values.slice(), 16u, /*preferCoopVec=*/false);
    });
    twice("a whole frame", [&](VkCommandBuffer cmd) {
        s.recordBeginFrame(cmd);
        auto st = s.recordResolveQueries(cmd, image.slice(), 256u);
        if (st.ok()) st = s.recordTrain(cmd);
        if (st.ok()) st = s.recordRasterGi(cmd, in, image.slice());
        return st;
    });
}

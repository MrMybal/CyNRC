// Copyright (c) 2026 CyNRC Contributors
// SPDX-License-Identifier: MIT

#include "cynrc/vk/session.hpp"

#include "cynnl/vk/compute_kernel.hpp"
#include "cynnl/vk/gather_kernel.hpp"

#include "composite_queries_spv.hpp"
#include "inline_eval_coopvec_spv.hpp"
#include "inline_eval_fp16_spv.hpp"
#include "nrc_indirect_dispatch_spv.hpp"
#include "prepare_bootstrap_spv.hpp"
#include "prepare_queries_spv.hpp"
#include "raster_gi_query_spv.hpp"
#include "raster_gi_upsample_spv.hpp"
#include "resolve_training_spv.hpp"

#include <algorithm>
#include <array>
#include <span>
#include <string>
#include <vector>

#define CYNRC_TRY(expr)                        \
    do {                                       \
        if (auto _cynrc_st = (expr); !_cynrc_st.ok()) { \
            return _cynrc_st;                  \
        }                                      \
    } while (false)

namespace cynrc::vk {

namespace {

using cynnl::vk::BindingHint;
using cynnl::vk::BufferSlice;
using cynnl::vk::ComputeKernel;

// ---------------------------------------------------------------------------
// Push-constant structs (bit-exact with shaders/kernels/*.slang)
// ---------------------------------------------------------------------------
struct IndirectDispatchPC {
    uint32_t maxItems;
    uint32_t workgroupSize;
    uint32_t countOffsetU32;
    uint32_t dstOffsetU32;
};

struct PrepareQueriesPC {
    NrcSpaceParams space;
    uint32_t maxQueries;
    uint32_t pad0;
    uint32_t pad1;
    uint32_t pad2;
};
static_assert(sizeof(PrepareQueriesPC) == 64);

struct CompositeQueriesPC {
    NrcSpaceParams space;
    uint32_t maxQueries;
    uint32_t maxPixels;
    uint32_t useAtomicAccum;
    uint32_t pad0;
};
static_assert(sizeof(CompositeQueriesPC) == 64);

struct PrepareBootstrapPC {
    NrcSpaceParams space;
    uint32_t maxRecords;
    uint32_t maxVertices;
    uint32_t allowBootstrap;
    uint32_t minTrainSteps;
};
static_assert(sizeof(PrepareBootstrapPC) == 64);

struct ResolveTrainingPC {
    NrcSpaceParams space;
    uint32_t maxRecords;
    uint32_t maxVertices;
    uint32_t maxTrainSamples;
    uint32_t pad0;
};
static_assert(sizeof(ResolveTrainingPC) == 64);

struct RasterGiQueryPC {
    NrcSpaceParams space;
    float cameraPos[3];
    uint32_t fullWidth;
    uint32_t fullHeight;
    uint32_t lowWidth;
    uint32_t lowHeight;
    uint32_t resDivisor;
};
static_assert(sizeof(RasterGiQueryPC) == 80);

struct RasterGiUpsamplePC {
    NrcSpaceParams space;
    uint32_t fullWidth;
    uint32_t fullHeight;
    uint32_t lowWidth;
    uint32_t lowHeight;
    uint32_t resDivisor;
    float bilateralDepthSigma;
    float bilateralNormalPow;
    uint32_t pad0;
};
static_assert(sizeof(RasterGiUpsamplePC) == 80);

struct InlineEvalPC {
    NrcSpaceParams space;
    uint32_t sampleCount;
    uint32_t pad0;
    uint32_t pad1;
    uint32_t pad2;
};
static_assert(sizeof(InlineEvalPC) == 64);

// Indirect dispatch slots in indirectCmdBuf (16 bytes each).
constexpr uint32_t kSlotQueries = 0u;
constexpr uint32_t kSlotTrainRecords = 16u;

Result<ComputeKernel> makeKernel(const cynnl::vk::VkContext& ctx,
                                 std::span<const uint32_t> spv,
                                 const char* entry,
                                 uint32_t storageBuffers,
                                 uint32_t pushConstantBytes,
                                 VkPipelineCache cache) {
    cynnl::vk::ComputeKernelDesc d{};
    d.spirv = spv;
    d.entryPoint = entry;
    d.storageBufferCount = storageBuffers;
    d.pushConstantBytes = pushConstantBytes;
    d.pipelineCache = cache;
    auto k = ComputeKernel::create(ctx, d);
    if (!k.ok()) {
        return Status::error(k.status().code, std::string("CyNRC: kernel ") + entry + ": " + k.status().message);
    }
    return k;
}

} // namespace

// ===========================================================================
// VkNrcSession::Impl
// ===========================================================================
struct VkNrcSession::Impl {
    NrcSpaceParams space{};
    cynnl::vk::VkContext ctx;
    NrcConfig cfg{};
    cynnl::vk::VkNetwork network;
    cynnl::vk::GatherKernel gather;
    cynnl::vk::DescriptorArena arena; // only without VK_KHR_push_descriptor

    uint32_t maxQueries = 0u;
    uint32_t maxTrainRecords = 0u;
    uint32_t maxTrainVertices = 0u;
    uint32_t maxRasterPixels = 0u;
    uint32_t maxFramesInFlight = 0u;

    uint64_t frameIndex = 0ull;

    ComputeKernel kIndirect;
    ComputeKernel kPrepareQueries;
    ComputeKernel kCompositeQueries;
    ComputeKernel kPrepareBootstrap;
    ComputeKernel kResolveTraining;
    ComputeKernel kRasterGiQuery;
    ComputeKernel kRasterGiUpsample;
    ComputeKernel kInlineFp16;
    ComputeKernel kInlineCoopVec;
    bool supportsInlineCoopVec = false;

    // Mode 1 Wavefront PT buffers
    cynnl::vk::GpuBuffer queryBuf;
    cynnl::vk::GpuBuffer queryCountBuf;
    cynnl::vk::GpuBuffer queryInBuf;
    cynnl::vk::GpuBuffer queryPredBuf;

    // Self-training buffers
    cynnl::vk::GpuBuffer trainRecordBuf;
    cynnl::vk::GpuBuffer trainRecordCountBuf;
    cynnl::vk::GpuBuffer trainVertexBuf;
    cynnl::vk::GpuBuffer trainVertexCountBuf;
    cynnl::vk::GpuBuffer recToBootBuf;
    cynnl::vk::GpuBuffer bootInBuf;
    cynnl::vk::GpuBuffer bootPredBuf;
    cynnl::vk::GpuBuffer bootCountBuf;
    cynnl::vk::GpuBuffer trainInBuf;
    cynnl::vk::GpuBuffer trainTgtBuf;
    cynnl::vk::GpuBuffer trainSampleCountBuf;
    cynnl::vk::GpuBuffer batchInBuf;
    cynnl::vk::GpuBuffer batchTgtBuf;
    cynnl::vk::GpuBuffer batchCountBuf;

    // Mode 3 Raster GI buffers
    cynnl::vk::GpuBuffer rasterInBuf;
    cynnl::vk::GpuBuffer rasterPredBuf;
    cynnl::vk::GpuBuffer rasterSlotBuf;  // low-res pixel -> compacted row (raster GI)
    cynnl::vk::GpuBuffer rasterCountBuf; // valid low-res pixels (raster GI)

    // Indirect dispatch commands: 4 slots x 16 bytes
    cynnl::vk::GpuBuffer indirectCmdBuf;

    // Mode 2: CyNNL inline descriptors (EMA and raw weights) over the live network buffers
    cynnl::vk::InlineEvalDescBuffer inlineDescEma;
    cynnl::vk::InlineEvalDescBuffer inlineDescMaster;

    Status bind(ComputeKernel& k, VkCommandBuffer cmd, std::span<const BufferSlice> bufs,
                const void* pc, uint32_t pcBytes, BindingHint hint) {
        return k.bind(cmd, bufs, pc, pcBytes, arena.valid() ? &arena : nullptr, hint);
    }

    Status recordBuildIndirect(VkCommandBuffer cmd, BufferSlice countBuf, uint32_t maxItems,
                               uint32_t wgSize, uint32_t dstSlotByteOffset) {
        const std::array<BufferSlice, 2> bufs = {countBuf, indirectCmdBuf.slice()};
        IndirectDispatchPC pc{};
        pc.maxItems = maxItems;
        pc.workgroupSize = wgSize;
        pc.countOffsetU32 = 0u;
        pc.dstOffsetU32 = dstSlotByteOffset / 4u;
        CYNRC_TRY(bind(kIndirect, cmd, bufs, &pc, sizeof(pc), BindingHint::Static));
        kIndirect.dispatch(cmd, 1u);
        return Status::success();
    }

    const cynnl::vk::InlineEvalDescBuffer& inlineDesc(bool useEma) const noexcept {
        return (useEma && cfg.enableEma) ? inlineDescEma : inlineDescMaster;
    }

    void writeTs(cynnl::vk::VkTimestampProfiler* prof, VkCommandBuffer cmd, uint32_t idx) const noexcept {
        if (prof != nullptr) {
            prof->writeTimestamp(cmd, idx, VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT);
        }
    }

    Status recordResolveTraining(VkCommandBuffer cmd, bool allowBootstrap, uint32_t minTrainSteps,
                                 cynnl::vk::VkTimestampProfiler* profiler, uint32_t tsBaseIdx);
};

// ===========================================================================
// VkNrcSession public lifecycle
// ===========================================================================
VkNrcSession::VkNrcSession() = default;
VkNrcSession::~VkNrcSession() = default;
VkNrcSession::VkNrcSession(VkNrcSession&&) noexcept = default;
VkNrcSession& VkNrcSession::operator=(VkNrcSession&&) noexcept = default;

Result<VkNrcSession> VkNrcSession::create(const cynnl::vk::VkContext& ctx, const VkNrcCreateInfo& info) {
    if (auto st = validateNrcConfig(info.config); !st.ok()) {
        return st;
    }

    const cynnl::NetworkConfig netCfg = buildCynnlNetworkConfig(info.config);
    const uint32_t maxQ = std::max(64u, info.maxQueries);
    const uint32_t maxRec = std::max(64u, info.maxTrainRecords);
    const uint32_t maxVtx = std::max(maxRec, info.maxTrainVertices);
    const uint32_t maxRasterPx = std::max(64u, info.maxRasterWidth * info.maxRasterHeight);

    // Every buffer below is bound whole to a storage descriptor: it must fit maxStorageBufferRange
    // (2^27 bytes guaranteed by Vulkan, usually 2^32 - 1 on desktop GPUs).
    const VkDeviceSize maxRange = ctx.limits().maxStorageBufferRange;
    const auto fits = [&](VkDeviceSize bytes) { return maxRange == 0u || bytes <= maxRange; };
    if (!fits(static_cast<VkDeviceSize>(maxQ) * sizeof(NrcQuery)) ||
        !fits(static_cast<VkDeviceSize>(maxQ) * kNrcInputDim * sizeof(float)) ||
        !fits(static_cast<VkDeviceSize>(maxVtx) * sizeof(NrcTrainVertex)) ||
        !fits(static_cast<VkDeviceSize>(maxVtx) * kNrcInputDim * sizeof(float)) ||
        !fits(static_cast<VkDeviceSize>(maxRasterPx) * kNrcInputDim * sizeof(float)) ||
        !fits(static_cast<VkDeviceSize>(maxRasterPx) * 4u * sizeof(float))) {
        return Status::error(StatusCode::InvalidArgument,
                             "CyNRC: a query / training / raster capacity exceeds maxStorageBufferRange; "
                             "reduce maxQueries, maxTrainVertices or the maximum raster size");
    }

    // Inference is fused (encoding + MLP in one pass): the inference batch limit costs no device
    // memory, so it covers the largest batch the session records (indirect calls are clamped to it).
    // Training activations follow maxTrainBatchSize = trainBatchSize.
    cynnl::vk::VkNetworkCreateInfo netInfo{};
    netInfo.config = netCfg;
    netInfo.maxInferBatchSize = std::max({maxQ, maxRasterPx, maxRec});
    netInfo.maxTrainBatchSize = info.config.trainBatchSize;
    netInfo.maxBatchSize = std::max(netInfo.maxInferBatchSize, netInfo.maxTrainBatchSize);
    netInfo.inferBackend = info.inferBackend;
    netInfo.trainBackend = info.trainBackend;
    netInfo.enableTraining = true;
    netInfo.enableFusedInference = true;
    netInfo.maxFramesInFlight = info.maxFramesInFlight;
    netInfo.pipelineCache = info.pipelineCache;

    auto netRes = cynnl::vk::VkNetwork::create(ctx, netInfo);
    if (!netRes.ok()) {
        return netRes.status();
    }

    auto impl = std::make_unique<Impl>();
    impl->network = std::move(netRes.value());
    impl->ctx = ctx;
    impl->cfg = info.config;
    impl->space = info.config.toSpaceParams();
    impl->maxQueries = maxQ;
    impl->maxTrainRecords = maxRec;
    impl->maxTrainVertices = maxVtx;
    impl->maxRasterPixels = maxRasterPx;
    impl->maxFramesInFlight = info.maxFramesInFlight;

    auto gatherRes = cynnl::vk::GatherKernel::create(ctx, info.maxFramesInFlight, info.pipelineCache);
    if (!gatherRes.ok()) {
        return gatherRes.status();
    }
    impl->gather = std::move(gatherRes.value());

    if (!ctx.capabilities().supportsPushDescriptor) {
        cynnl::vk::DescriptorArenaDesc ad{};
        ad.frameSlots = std::max(1u, info.maxFramesInFlight == 0u ? 3u : info.maxFramesInFlight);
        ad.maxBuffersPerSet = 16u;
        auto arenaRes = cynnl::vk::DescriptorArena::create(ctx, ad);
        if (!arenaRes.ok()) {
            return arenaRes.status();
        }
        impl->arena = std::move(arenaRes.value());
    }

    const VkPipelineCache cache = info.pipelineCache;
    auto mk = [&](ComputeKernel& dst, std::span<const uint32_t> spv, const char* entry,
                  uint32_t buffers, uint32_t pcBytes) -> Status {
        auto k = makeKernel(ctx, spv, entry, buffers, pcBytes, cache);
        if (!k.ok()) return k.status();
        dst = std::move(k.value());
        return Status::success();
    };
    CYNRC_TRY(mk(impl->kIndirect, shaders::getNrcIndirectDispatchSpv(), "mainBuildIndirectDispatch", 2u, sizeof(IndirectDispatchPC)));
    CYNRC_TRY(mk(impl->kPrepareQueries, shaders::getPrepareQueriesSpv(), "mainPrepareQueries", 3u, sizeof(PrepareQueriesPC)));
    CYNRC_TRY(mk(impl->kCompositeQueries, shaders::getCompositeQueriesSpv(), "mainCompositeQueries", 4u, sizeof(CompositeQueriesPC)));
    CYNRC_TRY(mk(impl->kPrepareBootstrap, shaders::getPrepareBootstrapSpv(), "mainPrepareBootstrap", 8u, sizeof(PrepareBootstrapPC)));
    CYNRC_TRY(mk(impl->kResolveTraining, shaders::getResolveTrainingSpv(), "mainResolveTraining", 9u, sizeof(ResolveTrainingPC)));
    CYNRC_TRY(mk(impl->kRasterGiQuery, shaders::getRasterGiQuerySpv(), "mainRasterGiQuery", 7u, sizeof(RasterGiQueryPC)));
    CYNRC_TRY(mk(impl->kRasterGiUpsample, shaders::getRasterGiUpsampleSpv(), "mainRasterGiUpsample", 6u, sizeof(RasterGiUpsamplePC)));
    CYNRC_TRY(mk(impl->kInlineFp16, shaders::getInlineEvalFp16Spv(), "mainInlineEvalFp16", 8u, sizeof(InlineEvalPC)));

    // Mode 2: descriptors of the live CyNNL buffers (EMA and raw weights)
    auto descEma = cynnl::vk::InlineEvalDescBuffer::create(ctx, impl->network, /*useEma=*/true);
    if (!descEma.ok()) return descEma.status();
    impl->inlineDescEma = std::move(descEma.value());
    auto descMaster = cynnl::vk::InlineEvalDescBuffer::create(ctx, impl->network, /*useEma=*/false);
    if (!descMaster.ok()) return descMaster.status();
    impl->inlineDescMaster = std::move(descMaster.value());

    const cynnl::vk::InlineCompatibility compat = cynnl::vk::queryInlineCompatibility(netCfg, ctx.capabilities());
    const bool coopVecLive = (impl->inlineDescEma.desc().flags & cynnl::vk::kInlineFlagCoopVecLive) != 0u;
    if (compat.coopVec.supported && coopVecLive) {
        if (auto s = mk(impl->kInlineCoopVec, shaders::getInlineEvalCoopvecSpv(), "mainInlineEvalCoopVec", 9u,
                        sizeof(InlineEvalPC)); s.ok()) {
            impl->supportsInlineCoopVec = true;
        }
    }

    // Persistent DEVICE_LOCAL buffers
    constexpr VkBufferUsageFlags kStorage =
        VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_SRC_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT;
    auto allocDev = [&](cynnl::vk::GpuBuffer& dst, VkDeviceSize bytes, VkBufferUsageFlags extra = 0u) -> Status {
        auto r = cynnl::vk::GpuBuffer::create(ctx, std::max<VkDeviceSize>(16u, bytes), kStorage | extra,
                                              VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);
        if (!r.ok()) return r.status();
        dst = std::move(r.value());
        return Status::success();
    };
    const VkDeviceSize inStride = kNrcInputDim * sizeof(float);
    const VkDeviceSize outStride = kNrcOutputDim * sizeof(float);
    const uint32_t batch = info.config.trainBatchSize;

    // Mode 1 buffers
    CYNRC_TRY(allocDev(impl->queryBuf, static_cast<VkDeviceSize>(maxQ) * sizeof(NrcQuery)));
    CYNRC_TRY(allocDev(impl->queryCountBuf, 16u));
    CYNRC_TRY(allocDev(impl->queryInBuf, maxQ * inStride));
    CYNRC_TRY(allocDev(impl->queryPredBuf, maxQ * outStride));

    // Self-training buffers
    CYNRC_TRY(allocDev(impl->trainRecordBuf, static_cast<VkDeviceSize>(maxRec) * sizeof(NrcTrainRecord)));
    CYNRC_TRY(allocDev(impl->trainRecordCountBuf, 16u));
    CYNRC_TRY(allocDev(impl->trainVertexBuf, static_cast<VkDeviceSize>(maxVtx) * sizeof(NrcTrainVertex)));
    CYNRC_TRY(allocDev(impl->trainVertexCountBuf, 16u));
    CYNRC_TRY(allocDev(impl->recToBootBuf, static_cast<VkDeviceSize>(maxRec) * sizeof(uint32_t)));
    CYNRC_TRY(allocDev(impl->bootInBuf, maxRec * inStride));
    CYNRC_TRY(allocDev(impl->bootPredBuf, maxRec * outStride));
    CYNRC_TRY(allocDev(impl->bootCountBuf, 16u));
    CYNRC_TRY(allocDev(impl->trainInBuf, maxVtx * inStride));
    CYNRC_TRY(allocDev(impl->trainTgtBuf, maxVtx * outStride));
    CYNRC_TRY(allocDev(impl->trainSampleCountBuf, 16u));
    CYNRC_TRY(allocDev(impl->batchInBuf, batch * inStride));
    CYNRC_TRY(allocDev(impl->batchTgtBuf, batch * outStride));
    CYNRC_TRY(allocDev(impl->batchCountBuf, 16u));

    // Mode 3 Raster GI buffers
    CYNRC_TRY(allocDev(impl->rasterInBuf, maxRasterPx * inStride));
    CYNRC_TRY(allocDev(impl->rasterPredBuf, maxRasterPx * outStride));
    CYNRC_TRY(allocDev(impl->rasterSlotBuf, static_cast<VkDeviceSize>(maxRasterPx) * sizeof(uint32_t)));
    CYNRC_TRY(allocDev(impl->rasterCountBuf, 16u));

    // Indirect dispatch commands
    CYNRC_TRY(allocDev(impl->indirectCmdBuf, 64u, VK_BUFFER_USAGE_INDIRECT_BUFFER_BIT));

    VkNrcSession session;
    session.impl_ = std::move(impl);
    return session;
}

// ===========================================================================
// 1. Frame Lifecycle & Buffers
// ===========================================================================
void VkNrcSession::beginFrame(uint32_t frameSlot) noexcept {
    if (impl_->maxFramesInFlight == 0u) {
        return; // implicit recycling (no explicit frames)
    }
    impl_->network.beginFrame(frameSlot);
    impl_->gather.beginFrame(frameSlot);
    if (impl_->arena.valid()) {
        impl_->arena.beginFrame(frameSlot % std::max(1u, impl_->arena.frameSlotCount()));
    }
}

void VkNrcSession::recordBeginFrame(VkCommandBuffer cmd) {
    const auto& tbl = impl_->ctx.table();
    tbl.vkCmdFillBuffer(cmd, impl_->queryCountBuf.handle(), 0u, 16u, 0u);
    tbl.vkCmdFillBuffer(cmd, impl_->trainRecordCountBuf.handle(), 0u, 16u, 0u);
    tbl.vkCmdFillBuffer(cmd, impl_->trainVertexCountBuf.handle(), 0u, 16u, 0u);
    impl_->ctx.barrierTransferToCompute(cmd);
}

cynnl::vk::BufferSlice VkNrcSession::queryBuffer() const noexcept { return impl_->queryBuf.slice(); }
cynnl::vk::BufferSlice VkNrcSession::queryCountBuffer() const noexcept { return impl_->queryCountBuf.slice(); }
cynnl::vk::BufferSlice VkNrcSession::trainRecordBuffer() const noexcept { return impl_->trainRecordBuf.slice(); }
cynnl::vk::BufferSlice VkNrcSession::trainRecordCountBuffer() const noexcept { return impl_->trainRecordCountBuf.slice(); }
cynnl::vk::BufferSlice VkNrcSession::trainVertexBuffer() const noexcept { return impl_->trainVertexBuf.slice(); }
cynnl::vk::BufferSlice VkNrcSession::trainVertexCountBuffer() const noexcept { return impl_->trainVertexCountBuf.slice(); }
cynnl::vk::BufferSlice VkNrcSession::resolvedTrainInputsBuffer() const noexcept { return impl_->trainInBuf.slice(); }
cynnl::vk::BufferSlice VkNrcSession::resolvedTrainTargetsBuffer() const noexcept { return impl_->trainTgtBuf.slice(); }
cynnl::vk::BufferSlice VkNrcSession::resolvedTrainCountBuffer() const noexcept { return impl_->trainSampleCountBuf.slice(); }

// ===========================================================================
// 2. Mode 1 — Wavefront PT Resolve (Indirect)
// ===========================================================================
Status VkNrcSession::recordResolveQueries(VkCommandBuffer cmd,
                                          cynnl::vk::BufferSlice hdrFramebuffer,
                                          uint32_t maxPixels,
                                          bool useEma,
                                          bool useAtomicAccum,
                                          cynnl::vk::VkTimestampProfiler* profiler,
                                          uint32_t tsBaseIdx) {
    auto& im = *impl_;
    const auto& tbl = im.ctx.table();
    im.writeTs(profiler, cmd, tsBaseIdx + 0u);

    // Indirect dispatch for PrepareQueries & CompositeQueries (wg = 64)
    CYNRC_TRY(im.recordBuildIndirect(cmd, im.queryCountBuf.slice(), im.maxQueries, 64u, kSlotQueries));
    im.ctx.barrierComputeToIndirectAndCompute(cmd);

    // Pass 1: PrepareQueries (NrcQuery[] -> queryInBuf[N*16])
    {
        const std::array<BufferSlice, 3> bufs = {im.queryBuf.slice(), im.queryCountBuf.slice(), im.queryInBuf.slice()};
        PrepareQueriesPC pc{};
        pc.space = im.space;
        pc.maxQueries = im.maxQueries;
        CYNRC_TRY(im.bind(im.kPrepareQueries, cmd, bufs, &pc, sizeof(pc), BindingHint::Static));
        tbl.vkCmdDispatchIndirect(cmd, im.indirectCmdBuf.handle(), kSlotQueries);
    }
    im.writeTs(profiler, cmd, tsBaseIdx + 1u);

    // Pass 2: CyNNL fused indirect inference (its entry barrier makes Pass 1 visible)
    CYNRC_TRY(im.network.recordInferIndirect(cmd, im.queryInBuf.slice(), im.queryPredBuf.slice(),
                                             im.queryCountBuf.slice(), im.maxQueries, useEma, 0u));
    im.ctx.barrierComputeToCompute(cmd);
    im.writeTs(profiler, cmd, tsBaseIdx + 2u);

    // Pass 3: CompositeQueries (remodulate & accumulate into the HDR framebuffer)
    {
        const std::array<BufferSlice, 4> bufs = {im.queryBuf.slice(), im.queryCountBuf.slice(),
                                                 im.queryPredBuf.slice(), hdrFramebuffer};
        CompositeQueriesPC pc{};
        pc.space = im.space;
        pc.maxQueries = im.maxQueries;
        pc.maxPixels = maxPixels;
        pc.useAtomicAccum = useAtomicAccum ? 1u : 0u;
        CYNRC_TRY(im.bind(im.kCompositeQueries, cmd, bufs, &pc, sizeof(pc), BindingHint::Transient));
        tbl.vkCmdDispatchIndirect(cmd, im.indirectCmdBuf.handle(), kSlotQueries);
    }
    im.ctx.barrierComputeToCompute(cmd);
    im.writeTs(profiler, cmd, tsBaseIdx + 3u);
    return Status::success();
}

// ===========================================================================
// 3. Self-Training (Bootstrap + Backward Resolution + Multi-Step CyNNL Train)
// ===========================================================================
Status VkNrcSession::Impl::recordResolveTraining(VkCommandBuffer cmd, bool allowBootstrap, uint32_t minTrainSteps,
                                                 cynnl::vk::VkTimestampProfiler* profiler, uint32_t tsBaseIdx) {
    const auto& tbl = ctx.table();
    writeTs(profiler, cmd, tsBaseIdx + 0u);

    // Zero internal training counters
    tbl.vkCmdFillBuffer(cmd, bootCountBuf.handle(), 0u, 16u, 0u);
    tbl.vkCmdFillBuffer(cmd, trainSampleCountBuf.handle(), 0u, 16u, 0u);
    ctx.barrierTransferToCompute(cmd);

    CYNRC_TRY(recordBuildIndirect(cmd, trainRecordCountBuf.slice(), maxTrainRecords, 64u, kSlotTrainRecords));
    ctx.barrierComputeToIndirectAndCompute(cmd);

    // Pass A: PrepareBootstrap (gated on the GPU optimizer step count of the CyNNL train state)
    {
        const std::array<BufferSlice, 8> bufs = {
            trainRecordBuf.slice(), trainRecordCountBuf.slice(), trainVertexBuf.slice(), trainVertexCountBuf.slice(),
            recToBootBuf.slice(), bootInBuf.slice(), bootCountBuf.slice(), network.trainStateBuffer(0u)};
        PrepareBootstrapPC pc{};
        pc.space = space;
        pc.maxRecords = maxTrainRecords;
        pc.maxVertices = maxTrainVertices;
        pc.allowBootstrap = allowBootstrap ? 1u : 0u;
        pc.minTrainSteps = minTrainSteps;
        CYNRC_TRY(bind(kPrepareBootstrap, cmd, bufs, &pc, sizeof(pc), BindingHint::Static));
        tbl.vkCmdDispatchIndirect(cmd, indirectCmdBuf.handle(), kSlotTrainRecords);
    }

    // Pass B: EMA cache on the terminal bootstrap vertices (0 samples when bootCount == 0)
    if (allowBootstrap) {
        CYNRC_TRY(network.recordInferIndirect(cmd, bootInBuf.slice(), bootPredBuf.slice(), bootCountBuf.slice(),
                                              maxTrainRecords, /*useEmaWeights=*/true, 0u));
    }
    ctx.barrierComputeToCompute(cmd);
    writeTs(profiler, cmd, tsBaseIdx + 1u);

    // Pass C: ResolveTrainingTargets (backward chain walk + demod + clamp HDR)
    {
        const std::array<BufferSlice, 9> bufs = {
            trainRecordBuf.slice(), trainRecordCountBuf.slice(), trainVertexBuf.slice(), trainVertexCountBuf.slice(),
            recToBootBuf.slice(), bootPredBuf.slice(), trainInBuf.slice(), trainTgtBuf.slice(),
            trainSampleCountBuf.slice()};
        ResolveTrainingPC pc{};
        pc.space = space;
        pc.maxRecords = maxTrainRecords;
        pc.maxVertices = maxTrainVertices;
        pc.maxTrainSamples = maxTrainVertices;
        CYNRC_TRY(bind(kResolveTraining, cmd, bufs, &pc, sizeof(pc), BindingHint::Static));
        tbl.vkCmdDispatchIndirect(cmd, indirectCmdBuf.handle(), kSlotTrainRecords);
    }
    ctx.barrierComputeToCompute(cmd);
    writeTs(profiler, cmd, tsBaseIdx + 2u);
    return Status::success();
}

Status VkNrcSession::recordResolveTrainingOnly(VkCommandBuffer cmd,
                                               bool allowBootstrap,
                                               cynnl::vk::VkTimestampProfiler* profiler,
                                               uint32_t tsBaseIdx) {
    return impl_->recordResolveTraining(cmd, allowBootstrap, /*minTrainSteps=*/0u, profiler, tsBaseIdx);
}

Status VkNrcSession::recordTrain(VkCommandBuffer cmd,
                                 uint32_t stepsOverride,
                                 cynnl::vk::VkTimestampProfiler* profiler,
                                 uint32_t tsBaseIdx) {
    auto& im = *impl_;
    CYNRC_TRY(im.recordResolveTraining(cmd, /*allowBootstrap=*/true, im.cfg.bootstrapMinTrainSteps, profiler, tsBaseIdx));

    const uint32_t steps = (stepsOverride > 0u) ? stepsOverride : im.cfg.trainStepsPerFrame;
    const uint32_t batchSize = im.cfg.trainBatchSize;

    for (uint32_t s = 0u; s < steps; ++s) {
        // CyNNL reservoir gather: same rule as CpuNetwork::trainStepGather (CpuNrcSession::resolveAndTrain)
        cynnl::vk::GatherRecordInfo gi{};
        gi.poolInputs = im.trainInBuf.slice();
        gi.poolTargets = im.trainTgtBuf.slice();
        gi.poolCountSlice = im.trainSampleCountBuf.slice(0u, sizeof(uint32_t));
        gi.maxPool = im.maxTrainVertices;
        gi.batchSize = batchSize;
        gi.seed = nrcTrainBatchSeed(im.frameIndex, s);
        gi.sequentialIfFits = (steps == 1u);
        gi.inputDim = kNrcInputDim;
        gi.targetDim = kNrcOutputDim;
        gi.outInputs = im.batchInBuf.slice();
        gi.outTargets = im.batchTgtBuf.slice();
        gi.outCount = im.batchCountBuf.slice(0u, sizeof(uint32_t));
        CYNRC_TRY(im.gather.record(cmd, gi));

        // Online training step (RelativeL2 + Adam + EMA); an empty batch is skipped on the GPU.
        CYNRC_TRY(im.network.recordTrainStepIndirect(cmd, gi.outInputs, gi.outTargets, gi.outCount, batchSize, 0u));
    }
    im.ctx.barrierComputeToCompute(cmd);

    ++im.frameIndex;
    im.writeTs(profiler, cmd, tsBaseIdx + 3u);
    return Status::success();
}

// ===========================================================================
// 4. Mode 2 — Inline Slang evaluation over the live CyNNL buffers
// ===========================================================================
InlineWeightBuffers VkNrcSession::inlineWeights(bool useEma) const noexcept {
    InlineWeightBuffers w{};
    const auto& desc = impl_->inlineDesc(useEma);
    w.desc = desc.slice();
    w.network = cynnl::vk::inlineInferBindings(impl_->network, useEma);
    w.useEma = useEma && impl_->cfg.enableEma;
    w.coopVecLive = (desc.desc().flags & cynnl::vk::kInlineFlagCoopVecLive) != 0u;
    w.valid = desc.valid();
    return w;
}

Status VkNrcSession::recordInlineEval(VkCommandBuffer cmd,
                                      cynnl::vk::BufferSlice samplesBuf,
                                      cynnl::vk::BufferSlice outRadBuf,
                                      uint32_t sampleCount,
                                      bool preferCoopVec,
                                      bool useEma) {
    if (sampleCount == 0u) {
        return Status::success();
    }
    auto& im = *impl_;
    const InlineWeightBuffers w = inlineWeights(useEma);
    const bool coopVec = preferCoopVec && im.supportsInlineCoopVec;

    std::vector<BufferSlice> bufs;
    bufs.reserve(9u);
    bufs.push_back(samplesBuf);
    bufs.push_back(w.desc);
    for (const BufferSlice& s : w.network.forPath(coopVec ? cynnl::vk::InlinePath::CoopVec : cynnl::vk::InlinePath::Fp16)) {
        bufs.push_back(s);
    }
    bufs.push_back(outRadBuf);

    InlineEvalPC pc{};
    pc.space = im.space;
    pc.sampleCount = sampleCount;

    // The network buffers may have just been written by recordTrain in this command buffer.
    im.ctx.barrierComputeToCompute(cmd);
    ComputeKernel& k = coopVec ? im.kInlineCoopVec : im.kInlineFp16;
    CYNRC_TRY(im.bind(k, cmd, bufs, &pc, sizeof(pc), BindingHint::Transient));
    k.dispatchLinear(cmd, (static_cast<uint64_t>(sampleCount) + 63u) / 64u);
    return Status::success();
}

// ===========================================================================
// 5. Mode 3 — Raster GI (Full / Half / Quarter + Edge-Aware Bilateral Upsample)
// ===========================================================================
Status VkNrcSession::recordRasterGi(VkCommandBuffer cmd,
                                    const RasterGiInputs& gbuf,
                                    cynnl::vk::BufferSlice indirectGiOut,
                                    bool useEma,
                                    cynnl::vk::VkTimestampProfiler* profiler,
                                    uint32_t tsBaseIdx) {
    if (gbuf.width == 0u || gbuf.height == 0u) {
        return Status::success();
    }
    auto& im = *impl_;
    const uint32_t div = std::max<uint32_t>(1u, static_cast<uint32_t>(gbuf.resolution));
    const uint32_t lowW = (gbuf.width + div - 1u) / div;
    const uint32_t lowH = (gbuf.height + div - 1u) / div;
    if (static_cast<uint64_t>(lowW) * lowH > im.maxRasterPixels) {
        return Status::error(StatusCode::InvalidArgument,
                             "CyNRC: recordRasterGi: G-buffer query resolution exceeds maxRasterWidth * maxRasterHeight");
    }
    const uint32_t lowPixels = lowW * lowH;
    im.writeTs(profiler, cmd, tsBaseIdx + 0u);

    // Reset the compaction counter (after any earlier use of it in this command buffer).
    im.ctx.barrierAllComputeTransfer(cmd);
    im.ctx.table().vkCmdFillBuffer(cmd, im.rasterCountBuf.handle(), 0u, 16u, 0u);
    im.ctx.barrierTransferToCompute(cmd);

    // Pass A: RasterGiQuery (pack the valid G-buffer pixels at Full/Half/Quarter resolution, compacted)
    {
        const std::array<BufferSlice, 7> bufs = {gbuf.gbufferPosRough, gbuf.gbufferNormalValid,
                                                 gbuf.gbufferDiffuseDepth, gbuf.gbufferSpecular, im.rasterInBuf.slice(),
                                                 im.rasterSlotBuf.slice(), im.rasterCountBuf.slice()};
        RasterGiQueryPC pc{};
        pc.space = im.space;
        gbuf.cameraPos.storeTo(pc.cameraPos);
        pc.fullWidth = gbuf.width;
        pc.fullHeight = gbuf.height;
        pc.lowWidth = lowW;
        pc.lowHeight = lowH;
        pc.resDivisor = div;
        CYNRC_TRY(im.bind(im.kRasterGiQuery, cmd, bufs, &pc, sizeof(pc), BindingHint::Transient));
        im.kRasterGiQuery.dispatch(cmd, (lowW + 7u) / 8u, (lowH + 7u) / 8u, 1u);
    }
    im.writeTs(profiler, cmd, tsBaseIdx + 1u);

    // Pass B: CyNNL fused inference on the valid pixels only (indirect count; its entry barrier makes
    // Pass A visible). lowPixels <= maxRasterPixels <= maxInferBatchSize, so nothing is capped.
    CYNRC_TRY(im.network.recordInferIndirect(cmd, im.rasterInBuf.slice(), im.rasterPredBuf.slice(),
                                             im.rasterCountBuf.slice(), lowPixels, useEma, 0u));
    im.ctx.barrierComputeToCompute(cmd);
    im.writeTs(profiler, cmd, tsBaseIdx + 2u);

    // Pass C: RasterGiUpsample (full-res remodulation, or bilateral upsample + remodulation)
    {
        const std::array<BufferSlice, 6> bufs = {gbuf.gbufferNormalValid, gbuf.gbufferDiffuseDepth,
                                                 gbuf.gbufferSpecular, im.rasterPredBuf.slice(), indirectGiOut,
                                                 im.rasterSlotBuf.slice()};
        RasterGiUpsamplePC pc{};
        pc.space = im.space;
        pc.fullWidth = gbuf.width;
        pc.fullHeight = gbuf.height;
        pc.lowWidth = lowW;
        pc.lowHeight = lowH;
        pc.resDivisor = div;
        pc.bilateralDepthSigma = gbuf.bilateralDepthSigma;
        pc.bilateralNormalPow = gbuf.bilateralNormalPower;
        CYNRC_TRY(im.bind(im.kRasterGiUpsample, cmd, bufs, &pc, sizeof(pc), BindingHint::Transient));
        im.kRasterGiUpsample.dispatch(cmd, (gbuf.width + 7u) / 8u, (gbuf.height + 7u) / 8u, 1u);
    }
    im.ctx.barrierComputeToCompute(cmd);
    im.writeTs(profiler, cmd, tsBaseIdx + 3u);
    return Status::success();
}

// ===========================================================================
// 6. Sync, Reset & Inspection
// ===========================================================================
Status VkNrcSession::uploadFromCpu(VkQueue queue, VkCommandPool pool, const CpuNrcSession& cpu) {
    impl_->space = cpu.spaceParams();
    impl_->frameIndex = cpu.frameIndex();
    // Weights, EMA, moments and step counters (the GPU train state follows the CPU optimizer state).
    return impl_->network.uploadFromCpu(queue, pool, cpu.network());
}

Status VkNrcSession::downloadToCpu(VkQueue queue, VkCommandPool pool, CpuNrcSession& cpu) const {
    return impl_->network.downloadToCpu(queue, pool, cpu.network());
}

Status VkNrcSession::resetCache(VkQueue queue, VkCommandPool pool, uint64_t newSeed) {
    if (newSeed != 0ull) {
        impl_->cfg.seed = newSeed;
    }
    impl_->frameIndex = 0ull;
    // Same weights as CpuNrcSession::create / resetCache with this seed (outputLayerInitScale included).
    return impl_->network.reinitialize(queue, pool, impl_->cfg.seed);
}

Result<float> VkNrcSession::readLastLoss(VkQueue queue, VkCommandPool pool) const {
    return impl_->network.readLastLoss(queue, pool);
}

Result<uint64_t> VkNrcSession::readTotalTrainSteps(VkQueue queue, VkCommandPool pool) const {
    return impl_->network.readStepCount(queue, pool, 0u);
}

Result<cynnl::vk::VkNetwork::TrainState> VkNrcSession::readTrainState(VkQueue queue, VkCommandPool pool) const {
    return impl_->network.readTrainState(queue, pool, 0u);
}

Status VkNrcSession::recordLossReadback(VkCommandBuffer cmd, cynnl::vk::BufferSlice dst) const {
    return impl_->network.recordLossReadback(cmd, dst, 0u);
}

void VkNrcSession::setSpaceParams(const NrcSpaceParams& params) noexcept {
    impl_->space = params;
}

const cynnl::vk::VkNetwork& VkNrcSession::network() const noexcept { return impl_->network; }
const NrcConfig& VkNrcSession::config() const noexcept { return impl_->cfg; }
const NrcSpaceParams& VkNrcSession::spaceParams() const noexcept { return impl_->space; }
uint64_t VkNrcSession::frameIndex() const noexcept { return impl_->frameIndex; }
bool VkNrcSession::supportsInlineCoopVec() const noexcept { return impl_->supportsInlineCoopVec; }

} // namespace cynrc::vk

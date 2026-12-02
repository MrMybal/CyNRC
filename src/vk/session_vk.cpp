// Copyright (c) 2026 CyNRC Contributors
// SPDX-License-Identifier: MIT

#include "cynrc/vk/session.hpp"

#include "cynnl/core/encoding.hpp"
#include "cynnl/core/mlp.hpp"

#include "composite_queries_spv.hpp"
#include "inline_eval_coopvec_spv.hpp"
#include "inline_eval_fp16_spv.hpp"
#include "nrc_chunk_count_spv.hpp"
#include "nrc_indirect_dispatch_spv.hpp"
#include "prepare_bootstrap_spv.hpp"
#include "prepare_queries_spv.hpp"
#include "prepare_train_batch_spv.hpp"
#include "raster_gi_query_spv.hpp"
#include "raster_gi_upsample_spv.hpp"
#include "resolve_training_spv.hpp"

#include <algorithm>
#include <array>
#include <cstring>
#include <span>
#include <vector>

namespace cynrc::vk {

namespace {

constexpr uint32_t kDescRingSize = 64u;

inline uint32_t wangHashCpu(uint32_t x) noexcept {
    x = (x ^ 61u) ^ (x >> 16u);
    x *= 9u;
    x = x ^ (x >> 4u);
    x *= 0x27d4eb2du;
    x = x ^ (x >> 15u);
    return x;
}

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
    uint32_t pad0;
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

struct PrepareTrainBatchPC {
    uint32_t maxTrainSamples;
    uint32_t batchSize;
    uint32_t stepSeed;
    uint32_t sequentialIfFits;
};
static_assert(sizeof(PrepareTrainBatchPC) == 16);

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
    uint32_t sliceCount;
    uint32_t paddedEncDim;
    uint32_t numLayers;
    float leakyAlpha;
    float softplusBeta;
    float safeExpMaxLog;
    uint32_t pad0;
};
static_assert(sizeof(InlineEvalPC) == 80);

struct InlineEvalCoopVecPC {
    NrcSpaceParams space;
    uint32_t sampleCount;
    uint32_t sliceCount;
    uint32_t paddedEncDim;
    uint32_t numLayers;
    uint32_t hiddenWidth;
    uint32_t useOptimalLayout;
    float leakyAlpha;
    float softplusBeta;
    float safeExpMaxLog;
    uint32_t pad0;
    uint32_t pad1;
    uint32_t pad2;
};
static_assert(sizeof(InlineEvalCoopVecPC) == 96);

// Inline CyNNL descriptor structs (bit-exact with CyNNL shaders/public/cynnl_*.slang)
struct GpuEncodingSliceDesc {
    uint32_t type = 0;
    uint32_t inputOffset = 0;
    uint32_t inputDim = 0;
    uint32_t outOffset = 0;
    uint32_t outDim = 0;
    uint32_t paramOffset = 0;
    uint32_t levelOffset = 0;
    uint32_t numLevelsOrFreqs = 0;
    uint32_t auxFlagOrFeatures = 0;
    uint32_t pad0 = 0;
    uint32_t pad1 = 0;
    uint32_t pad2 = 0;
};

struct GpuGridLevelDesc {
    uint32_t resolution = 0;
    uint32_t entryCount = 0;
    uint32_t paramOffset = 0;
    uint32_t isDense = 0;
};

struct GpuLayerDesc {
    uint32_t inDim = 0;
    uint32_t outDim = 0;
    uint32_t weightOffset = 0;
    uint32_t biasOffset = 0;
    uint32_t activation = 0;
    uint32_t useBias = 1;
    uint32_t quantWeightByteOff = 0;
    uint32_t quantScaleOffset = 0;
    uint32_t quantRowStride = 0;
    uint32_t pad0 = 0;
    uint32_t pad1 = 0;
    uint32_t pad2 = 0;
};

struct GpuCoopLayerMeta {
    uint32_t inDim = 0;
    uint32_t outDim = 0;
    uint32_t paddedIn = 0;
    uint32_t paddedOut = 0;
    uint32_t srcWeightOffset = 0;
    uint32_t srcBiasOffset = 0;
    uint32_t dstWeightHalfOff = 0;
    uint32_t dstBiasHalfOff = 0;
    uint32_t optWeightByteOff = 0;
    uint32_t useBias = 1;
    uint32_t activation = 0;
    uint32_t pad0 = 0;
};

struct ComputePipelineObj {
    VkDescriptorSetLayout descLayout = VK_NULL_HANDLE;
    VkPipelineLayout pipelineLayout = VK_NULL_HANDLE;
    VkPipeline pipeline = VK_NULL_HANDLE;
    std::array<VkDescriptorSet, kDescRingSize> sets{};
    uint32_t nextIdx = 0u;

    VkDescriptorSet nextSet() noexcept {
        VkDescriptorSet s = sets[nextIdx];
        nextIdx = (nextIdx + 1u) % kDescRingSize;
        return s;
    }

    void destroy(const cynnl::vk::VkContext& ctx) noexcept {
        const auto& tbl = ctx.table();
        if (pipeline != VK_NULL_HANDLE) {
            tbl.vkDestroyPipeline(ctx.device(), pipeline, nullptr);
            pipeline = VK_NULL_HANDLE;
        }
        if (pipelineLayout != VK_NULL_HANDLE) {
            tbl.vkDestroyPipelineLayout(ctx.device(), pipelineLayout, nullptr);
            pipelineLayout = VK_NULL_HANDLE;
        }
        if (descLayout != VK_NULL_HANDLE) {
            tbl.vkDestroyDescriptorSetLayout(ctx.device(), descLayout, nullptr);
            descLayout = VK_NULL_HANDLE;
        }
    }
};

Status buildComputePipeline(const cynnl::vk::VkContext& ctx,
                            VkDescriptorPool pool,
                            std::span<const uint32_t> spv,
                            const char* entryName,
                            uint32_t storageBindingCount,
                            uint32_t pushConstantSize,
                            ComputePipelineObj& out) {
    const auto& tbl = ctx.table();

    std::vector<VkDescriptorSetLayoutBinding> bindings(storageBindingCount);
    for (uint32_t i = 0u; i < storageBindingCount; ++i) {
        bindings[i].binding = i;
        bindings[i].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
        bindings[i].descriptorCount = 1u;
        bindings[i].stageFlags = VK_SHADER_STAGE_COMPUTE_BIT;
    }

    VkDescriptorSetLayoutCreateInfo dslci{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO};
    dslci.bindingCount = storageBindingCount;
    dslci.pBindings = bindings.data();
    if (tbl.vkCreateDescriptorSetLayout(ctx.device(), &dslci, nullptr, &out.descLayout) != VK_SUCCESS) {
        return Status::error(StatusCode::IoError, "CyNRC: vkCreateDescriptorSetLayout failed");
    }

    VkPushConstantRange pcr{};
    pcr.stageFlags = VK_SHADER_STAGE_COMPUTE_BIT;
    pcr.offset = 0u;
    pcr.size = pushConstantSize;

    VkPipelineLayoutCreateInfo plci{VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO};
    plci.setLayoutCount = 1u;
    plci.pSetLayouts = &out.descLayout;
    plci.pushConstantRangeCount = (pushConstantSize > 0u) ? 1u : 0u;
    plci.pPushConstantRanges = (pushConstantSize > 0u) ? &pcr : nullptr;
    if (tbl.vkCreatePipelineLayout(ctx.device(), &plci, nullptr, &out.pipelineLayout) != VK_SUCCESS) {
        return Status::error(StatusCode::IoError, "CyNRC: vkCreatePipelineLayout failed");
    }

    VkShaderModuleCreateInfo smci{VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO};
    smci.codeSize = spv.size() * sizeof(uint32_t);
    smci.pCode = spv.data();
    VkShaderModule mod = VK_NULL_HANDLE;
    if (tbl.vkCreateShaderModule(ctx.device(), &smci, nullptr, &mod) != VK_SUCCESS) {
        return Status::error(StatusCode::IoError, "CyNRC: vkCreateShaderModule failed");
    }

    VkPipelineShaderStageCreateInfo stage{VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO};
    stage.stage = VK_SHADER_STAGE_COMPUTE_BIT;
    stage.module = mod;
    stage.pName = entryName;

    VkComputePipelineCreateInfo cpci{VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO};
    cpci.stage = stage;
    cpci.layout = out.pipelineLayout;

    const VkResult res = tbl.vkCreateComputePipelines(ctx.device(), VK_NULL_HANDLE, 1u, &cpci, nullptr, &out.pipeline);
    tbl.vkDestroyShaderModule(ctx.device(), mod, nullptr);
    if (res != VK_SUCCESS) {
        return Status::error(StatusCode::IoError, std::string("CyNRC: vkCreateComputePipelines failed for ") + entryName);
    }

    std::array<VkDescriptorSetLayout, kDescRingSize> layouts{};
    layouts.fill(out.descLayout);
    VkDescriptorSetAllocateInfo dsai{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO};
    dsai.descriptorPool = pool;
    dsai.descriptorSetCount = kDescRingSize;
    dsai.pSetLayouts = layouts.data();
    if (tbl.vkAllocateDescriptorSets(ctx.device(), &dsai, out.sets.data()) != VK_SUCCESS) {
        return Status::error(StatusCode::IoError, "CyNRC: vkAllocateDescriptorSets failed");
    }

    return Status::success();
}

void writeStorageDescriptors(const cynnl::vk::VkContext& ctx,
                             VkDescriptorSet set,
                             std::span<const cynnl::vk::BufferSlice> slices) {
    std::array<VkDescriptorBufferInfo, 12> infos{};
    std::array<VkWriteDescriptorSet, 12> writes{};
    for (size_t i = 0; i < slices.size(); ++i) {
        infos[i].buffer = slices[i].buffer;
        infos[i].offset = slices[i].offset;
        infos[i].range = slices[i].size;

        writes[i] = VkWriteDescriptorSet{VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET};
        writes[i].dstSet = set;
        writes[i].dstBinding = static_cast<uint32_t>(i);
        writes[i].descriptorCount = 1u;
        writes[i].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
        writes[i].pBufferInfo = &infos[i];
    }
    ctx.table().vkUpdateDescriptorSets(ctx.device(), static_cast<uint32_t>(slices.size()),
                                       writes.data(), 0u, nullptr);
}

Status flattenEncodingForInline(const cynnl::EncodingConfig& cfg,
                                uint32_t baseInputOffset,
                                uint32_t& curOutOffset,
                                uint64_t& curParamOffset,
                                std::vector<GpuEncodingSliceDesc>& outSlices,
                                std::vector<GpuGridLevelDesc>& outLevels) {
    if (cfg.type == cynnl::EncodingType::Composite) {
        const uint32_t startOut = curOutOffset;
        for (const auto& sl : cfg.slices) {
            if (auto st = flattenEncodingForInline(sl.config, baseInputOffset + sl.inputOffset,
                                                   curOutOffset, curParamOffset, outSlices, outLevels); !st.ok()) {
                return st;
            }
        }
        const uint32_t rawSpan = curOutOffset - startOut;
        if (cfg.alignOutputTo16) {
            curOutOffset = startOut + cynnl::alignUp16(rawSpan);
        }
        return Status::success();
    }

    auto encRes = cynnl::createEncoding(cfg);
    if (!encRes.ok()) {
        return encRes.status();
    }
    const auto& enc = *encRes.value();

    GpuEncodingSliceDesc d{};
    d.type = static_cast<uint32_t>(cfg.type);
    d.inputOffset = baseInputOffset;
    d.inputDim = enc.inputDim();
    d.outOffset = curOutOffset;
    d.outDim = enc.outputDim();
    d.paramOffset = static_cast<uint32_t>(curParamOffset);
    d.levelOffset = static_cast<uint32_t>(outLevels.size());

    switch (cfg.type) {
    case cynnl::EncodingType::Frequency:
    case cynnl::EncodingType::TriangleWave:
        d.numLevelsOrFreqs = cfg.numFrequencies;
        d.auxFlagOrFeatures = cfg.includeIdentity ? 1u : 0u;
        break;
    case cynnl::EncodingType::OneBlob:
        d.numLevelsOrFreqs = cfg.numBins;
        break;
    case cynnl::EncodingType::SphericalHarmonics:
        d.numLevelsOrFreqs = cfg.shDegree;
        d.auxFlagOrFeatures = cfg.normalizeInput ? 1u : 0u;
        break;
    case cynnl::EncodingType::MultiResGrid2D:
    case cynnl::EncodingType::MultiResHashGrid3D:
        d.numLevelsOrFreqs = cfg.numLevels;
        d.auxFlagOrFeatures = cfg.featuresPerLevel;
        for (const auto& lvl : enc.gridLevels()) {
            outLevels.push_back(GpuGridLevelDesc{
                .resolution = lvl.resolution,
                .entryCount = lvl.entryCount,
                .paramOffset = lvl.paramOffset,
                .isDense = lvl.isDense ? 1u : 0u
            });
        }
        break;
    default:
        break;
    }

    outSlices.push_back(d);
    curOutOffset += enc.outputDim();
    curParamOffset += enc.paramCount();
    return Status::success();
}

} // namespace

// ===========================================================================
// VkNrcSession::Impl
// ===========================================================================
struct VkNrcSession::Impl {
    explicit Impl(cynnl::vk::VkNetwork net) : network(std::move(net)) {}

    NrcSpaceParams space{};
    const cynnl::vk::VkContext* ctx = nullptr;
    NrcConfig cfg{};
    cynnl::vk::VkNetwork network;

    uint32_t maxQueries = 0u;
    uint32_t maxTrainRecords = 0u;
    uint32_t maxTrainVertices = 0u;
    uint32_t maxRasterPixels = 0u;
    uint32_t inferChunkSize = 0u;

    uint64_t frameIndex = 0ull;
    uint64_t totalTrainSteps = 0ull;

    VkDescriptorPool descPool = VK_NULL_HANDLE;
    ComputePipelineObj pipeIndirect;
    ComputePipelineObj pipeChunkCount;
    ComputePipelineObj pipePrepareQueries;
    ComputePipelineObj pipeCompositeQueries;
    ComputePipelineObj pipePrepareBootstrap;
    ComputePipelineObj pipeResolveTraining;
    ComputePipelineObj pipePrepareTrainBatch;
    ComputePipelineObj pipeRasterGiQuery;
    ComputePipelineObj pipeRasterGiUpsample;
    ComputePipelineObj pipeInlineFp16;
    ComputePipelineObj pipeInlineCoopVec;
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

    // Indirect dispatch & chunking buffers
    cynnl::vk::GpuBuffer indirectCmdBuf; // 4 slots x 16 bytes
    cynnl::vk::GpuBuffer chunkCountBuf;  // 16 bytes

    // Mode 2 Inline weight mirror buffers
    cynnl::vk::GpuBuffer inlineSlicesBuf;
    cynnl::vk::GpuBuffer inlineGridLevelsBuf;
    cynnl::vk::GpuBuffer inlineEncParamsBuf;
    cynnl::vk::GpuBuffer inlineLayersBuf;
    cynnl::vk::GpuBuffer inlineFp16ParamsBuf;
    cynnl::vk::GpuBuffer inlineCoopLayersBuf;
    cynnl::vk::GpuBuffer inlineCoopWeightsBuf;
    cynnl::vk::GpuBuffer inlineCoopBiasesBuf;
    std::vector<GpuCoopLayerMeta> hostCoopLayers;
    uint32_t inlineSliceCount = 0u;
    uint32_t inlinePaddedEncDim = 0u;
    uint32_t inlineNumLayers = 0u;
    uint32_t inlineCoopWeightHalfCount = 0u;
    uint32_t inlineCoopBiasHalfCount = 0u;
    bool inlineWeightsReady = false;

    ~Impl() {
        if (ctx == nullptr) {
            return;
        }
        pipeIndirect.destroy(*ctx);
        pipeChunkCount.destroy(*ctx);
        pipePrepareQueries.destroy(*ctx);
        pipeCompositeQueries.destroy(*ctx);
        pipePrepareBootstrap.destroy(*ctx);
        pipeResolveTraining.destroy(*ctx);
        pipePrepareTrainBatch.destroy(*ctx);
        pipeRasterGiQuery.destroy(*ctx);
        pipeRasterGiUpsample.destroy(*ctx);
        pipeInlineFp16.destroy(*ctx);
        pipeInlineCoopVec.destroy(*ctx);
        if (descPool != VK_NULL_HANDLE) {
            ctx->table().vkDestroyDescriptorPool(ctx->device(), descPool, nullptr);
            descPool = VK_NULL_HANDLE;
        }
    }

    void recordBuildIndirect(VkCommandBuffer cmd,
                             cynnl::vk::BufferSlice countBuf,
                             uint32_t maxItems,
                             uint32_t wgSize,
                             uint32_t dstSlotByteOffset) {
        VkDescriptorSet ds = pipeIndirect.nextSet();
        const std::array<cynnl::vk::BufferSlice, 2> bufs = {countBuf, indirectCmdBuf.slice()};
        writeStorageDescriptors(*ctx, ds, bufs);

        IndirectDispatchPC pc{};
        pc.maxItems = maxItems;
        pc.workgroupSize = wgSize;
        pc.countOffsetU32 = 0u;
        pc.dstOffsetU32 = dstSlotByteOffset / 4u;

        const auto& tbl = ctx->table();
        tbl.vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pipeIndirect.pipeline);
        tbl.vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pipeIndirect.pipelineLayout,
                                    0u, 1u, &ds, 0u, nullptr);
        tbl.vkCmdPushConstants(cmd, pipeIndirect.pipelineLayout, VK_SHADER_STAGE_COMPUTE_BIT,
                               0u, sizeof(pc), &pc);
        tbl.vkCmdDispatch(cmd, 1u, 1u, 1u);
    }

    void recordBuildChunkCount(VkCommandBuffer cmd,
                               cynnl::vk::BufferSlice totalCountBuf,
                               uint32_t maxTotalItems,
                               uint32_t chunkOffset,
                               uint32_t chunkSize) {
        VkDescriptorSet ds = pipeChunkCount.nextSet();
        const std::array<cynnl::vk::BufferSlice, 2> bufs = {totalCountBuf, chunkCountBuf.slice()};
        writeStorageDescriptors(*ctx, ds, bufs);

        IndirectDispatchPC pc{};
        pc.maxItems = maxTotalItems;
        pc.workgroupSize = chunkSize;
        pc.countOffsetU32 = chunkOffset;
        pc.dstOffsetU32 = 0u;

        const auto& tbl = ctx->table();
        tbl.vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pipeChunkCount.pipeline);
        tbl.vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pipeChunkCount.pipelineLayout,
                                    0u, 1u, &ds, 0u, nullptr);
        tbl.vkCmdPushConstants(cmd, pipeChunkCount.pipelineLayout, VK_SHADER_STAGE_COMPUTE_BIT,
                               0u, sizeof(pc), &pc);
        tbl.vkCmdDispatch(cmd, 1u, 1u, 1u);
    }

    void writeTs(cynnl::vk::VkTimestampProfiler* prof, VkCommandBuffer cmd, uint32_t idx) const noexcept {
        if (prof != nullptr) {
            prof->writeTimestamp(cmd, idx, VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT);
        }
    }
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

    // Align chunk size to 64 samples -> 64 * 3 * 4 = 768 bytes & 64 * 16 * 4 = 4096 bytes
    // Wait: align to 64 -> 64 * 3 * 4 = 768 (multiple of 256!) and 64 * 16 * 4 = 4096 (multiple of 256!)
    const uint32_t minRequiredBatch = std::max({info.config.trainBatchSize, maxRec, 1024u});
    const uint32_t desiredChunk = std::max(minRequiredBatch, cynnl::alignUp(info.maxInferChunkSize, 64u));
    const uint32_t netBatchSize = cynnl::alignUp(std::min(std::max({maxQ, maxRasterPx, minRequiredBatch}), desiredChunk), 64u);

    cynnl::vk::VkNetworkCreateInfo netInfo{};
    netInfo.config = netCfg;
    netInfo.maxBatchSize = netBatchSize;
    netInfo.inferBackend = info.inferBackend;
    netInfo.trainBackend = info.trainBackend;
    netInfo.enableTraining = true;

    auto netRes = cynnl::vk::VkNetwork::create(ctx, netInfo);
    if (!netRes.ok()) {
        return netRes.status();
    }

    auto impl = std::make_unique<Impl>(std::move(netRes.value()));
    impl->ctx = &ctx;
    impl->cfg = info.config;
    impl->space = info.config.toSpaceParams();
    impl->maxQueries = maxQ;
    impl->maxTrainRecords = maxRec;
    impl->maxTrainVertices = maxVtx;
    impl->maxRasterPixels = maxRasterPx;
    impl->inferChunkSize = netBatchSize;

    // Descriptor pool for up to 11 pipelines * kDescRingSize
    const uint32_t maxSets = 11u * kDescRingSize;
    VkDescriptorPoolSize poolSize{};
    poolSize.type = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
    poolSize.descriptorCount = maxSets * 10u;

    VkDescriptorPoolCreateInfo dpci{VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO};
    dpci.maxSets = maxSets;
    dpci.poolSizeCount = 1u;
    dpci.pPoolSizes = &poolSize;
    if (ctx.table().vkCreateDescriptorPool(ctx.device(), &dpci, nullptr, &impl->descPool) != VK_SUCCESS) {
        return Status::error(StatusCode::IoError, "CyNRC: vkCreateDescriptorPool failed");
    }

    auto fail = [](const Status& s) { return !s.ok(); };
    if (auto s = buildComputePipeline(ctx, impl->descPool, shaders::getNrcIndirectDispatchSpv(),
            "mainBuildIndirectDispatch", 2u, sizeof(IndirectDispatchPC), impl->pipeIndirect); fail(s)) return s;
    if (auto s = buildComputePipeline(ctx, impl->descPool, shaders::getNrcChunkCountSpv(),
            "mainBuildChunkCount", 2u, sizeof(IndirectDispatchPC), impl->pipeChunkCount); fail(s)) return s;
    if (auto s = buildComputePipeline(ctx, impl->descPool, shaders::getPrepareQueriesSpv(),
            "mainPrepareQueries", 3u, sizeof(PrepareQueriesPC), impl->pipePrepareQueries); fail(s)) return s;
    if (auto s = buildComputePipeline(ctx, impl->descPool, shaders::getCompositeQueriesSpv(),
            "mainCompositeQueries", 4u, sizeof(CompositeQueriesPC), impl->pipeCompositeQueries); fail(s)) return s;
    if (auto s = buildComputePipeline(ctx, impl->descPool, shaders::getPrepareBootstrapSpv(),
            "mainPrepareBootstrap", 7u, sizeof(PrepareBootstrapPC), impl->pipePrepareBootstrap); fail(s)) return s;
    if (auto s = buildComputePipeline(ctx, impl->descPool, shaders::getResolveTrainingSpv(),
            "mainResolveTraining", 9u, sizeof(ResolveTrainingPC), impl->pipeResolveTraining); fail(s)) return s;
    if (auto s = buildComputePipeline(ctx, impl->descPool, shaders::getPrepareTrainBatchSpv(),
            "mainPrepareTrainBatch", 6u, sizeof(PrepareTrainBatchPC), impl->pipePrepareTrainBatch); fail(s)) return s;
    if (auto s = buildComputePipeline(ctx, impl->descPool, shaders::getRasterGiQuerySpv(),
            "mainRasterGiQuery", 5u, sizeof(RasterGiQueryPC), impl->pipeRasterGiQuery); fail(s)) return s;
    if (auto s = buildComputePipeline(ctx, impl->descPool, shaders::getRasterGiUpsampleSpv(),
            "mainRasterGiUpsample", 5u, sizeof(RasterGiUpsamplePC), impl->pipeRasterGiUpsample); fail(s)) return s;
    if (auto s = buildComputePipeline(ctx, impl->descPool, shaders::getInlineEvalFp16Spv(),
            "mainInlineEvalFp16", 7u, sizeof(InlineEvalPC), impl->pipeInlineFp16); fail(s)) return s;

    if (ctx.capabilities().supportsCoopVec && impl->network.encodedDim() <= 128u) {
        if (auto s = buildComputePipeline(ctx, impl->descPool, shaders::getInlineEvalCoopvecSpv(),
                "mainInlineEvalCoopVec", 8u, sizeof(InlineEvalCoopVecPC), impl->pipeInlineCoopVec); s.ok()) {
            impl->supportsInlineCoopVec = true;
        }
    }

    // Allocate persistent DEVICE_LOCAL GPU buffers
    constexpr VkBufferUsageFlags kStorage =
        VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_SRC_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT;
    constexpr VkMemoryPropertyFlags kDevMem = VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT;
    constexpr VkMemoryPropertyFlags kHostMem =
        VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT;

    auto allocDev = [&](cynnl::vk::GpuBuffer& dst, VkDeviceSize bytes, VkBufferUsageFlags extra = 0u) -> Status {
        auto r = cynnl::vk::GpuBuffer::create(ctx, std::max<VkDeviceSize>(16u, bytes), kStorage | extra, kDevMem);
        if (!r.ok()) return r.status();
        dst = std::move(r.value());
        return Status::success();
    };
    auto allocHostInit = [&](cynnl::vk::GpuBuffer& dst, const void* data, VkDeviceSize bytes) -> Status {
        auto r = cynnl::vk::GpuBuffer::create(ctx, std::max<VkDeviceSize>(16u, bytes), kStorage, kHostMem);
        if (!r.ok()) return r.status();
        dst = std::move(r.value());
        return (data != nullptr && bytes > 0u) ? dst.uploadHost(data, bytes) : Status::success();
    };

    // Mode 1 buffers
    if (auto s = allocDev(impl->queryBuf, static_cast<VkDeviceSize>(maxQ) * sizeof(NrcQuery)); fail(s)) return s;
    if (auto s = allocDev(impl->queryCountBuf, 16u); fail(s)) return s;
    if (auto s = allocDev(impl->queryInBuf, static_cast<VkDeviceSize>(maxQ) * kNrcInputDim * sizeof(float)); fail(s)) return s;
    if (auto s = allocDev(impl->queryPredBuf, static_cast<VkDeviceSize>(maxQ) * kNrcOutputDim * sizeof(float)); fail(s)) return s;

    // Self-training buffers
    if (auto s = allocDev(impl->trainRecordBuf, static_cast<VkDeviceSize>(maxRec) * sizeof(NrcTrainRecord)); fail(s)) return s;
    if (auto s = allocDev(impl->trainRecordCountBuf, 16u); fail(s)) return s;
    if (auto s = allocDev(impl->trainVertexBuf, static_cast<VkDeviceSize>(maxVtx) * sizeof(NrcTrainVertex)); fail(s)) return s;
    if (auto s = allocDev(impl->trainVertexCountBuf, 16u); fail(s)) return s;
    if (auto s = allocDev(impl->recToBootBuf, static_cast<VkDeviceSize>(maxRec) * sizeof(uint32_t)); fail(s)) return s;
    if (auto s = allocDev(impl->bootInBuf, static_cast<VkDeviceSize>(maxRec) * kNrcInputDim * sizeof(float)); fail(s)) return s;
    if (auto s = allocDev(impl->bootPredBuf, static_cast<VkDeviceSize>(maxRec) * kNrcOutputDim * sizeof(float)); fail(s)) return s;
    if (auto s = allocDev(impl->bootCountBuf, 16u); fail(s)) return s;
    if (auto s = allocDev(impl->trainInBuf, static_cast<VkDeviceSize>(maxVtx) * kNrcInputDim * sizeof(float)); fail(s)) return s;
    if (auto s = allocDev(impl->trainTgtBuf, static_cast<VkDeviceSize>(maxVtx) * kNrcOutputDim * sizeof(float)); fail(s)) return s;
    if (auto s = allocDev(impl->trainSampleCountBuf, 16u); fail(s)) return s;
    if (auto s = allocDev(impl->batchInBuf, static_cast<VkDeviceSize>(info.config.trainBatchSize) * kNrcInputDim * sizeof(float)); fail(s)) return s;
    if (auto s = allocDev(impl->batchTgtBuf, static_cast<VkDeviceSize>(info.config.trainBatchSize) * kNrcOutputDim * sizeof(float)); fail(s)) return s;
    if (auto s = allocDev(impl->batchCountBuf, 16u); fail(s)) return s;

    // Mode 3 Raster GI buffers
    if (auto s = allocDev(impl->rasterInBuf, static_cast<VkDeviceSize>(maxRasterPx) * kNrcInputDim * sizeof(float)); fail(s)) return s;
    if (auto s = allocDev(impl->rasterPredBuf, static_cast<VkDeviceSize>(maxRasterPx) * kNrcOutputDim * sizeof(float)); fail(s)) return s;

    // Indirect command & chunk buffers
    if (auto s = allocDev(impl->indirectCmdBuf, 64u, VK_BUFFER_USAGE_INDIRECT_BUFFER_BIT); fail(s)) return s;
    if (auto s = allocDev(impl->chunkCountBuf, 16u); fail(s)) return s;

    // Mode 2 Inline descriptor buffers (flattened encoding + MLP layer descriptors)
    std::vector<GpuEncodingSliceDesc> slices;
    std::vector<GpuGridLevelDesc> levels;
    uint32_t curOut = 0u;
    uint64_t curParam = 0ull;
    if (auto s = flattenEncodingForInline(netCfg.encoding, 0u, curOut, curParam, slices, levels); fail(s)) return s;
    if (levels.empty()) {
        levels.push_back(GpuGridLevelDesc{});
    }

    auto mlpRes = cynnl::CpuMlp::create(curOut, netCfg.mlp, 1u);
    if (!mlpRes.ok()) return mlpRes.status();
    const auto& mlp = mlpRes.value();

    std::vector<GpuLayerDesc> layers(mlp.layers().size());
    impl->hostCoopLayers.resize(mlp.layers().size());
    uint32_t cWOff = 0u, cBOff = 0u;
    for (size_t l = 0; l < mlp.layers().size(); ++l) {
        const auto& lay = mlp.layers()[l];
        const uint32_t padIn = cynnl::alignUp16(lay.inDim);
        const uint32_t padOut = cynnl::alignUp16(lay.outDim);
        layers[l] = GpuLayerDesc{
            .inDim = lay.inDim,
            .outDim = lay.outDim,
            .weightOffset = lay.weightOffset,
            .biasOffset = lay.biasOffset,
            .activation = static_cast<uint32_t>(lay.activation),
            .useBias = netCfg.mlp.useBias ? 1u : 0u
        };
        impl->hostCoopLayers[l] = GpuCoopLayerMeta{
            .inDim = lay.inDim,
            .outDim = lay.outDim,
            .paddedIn = padIn,
            .paddedOut = padOut,
            .srcWeightOffset = lay.weightOffset,
            .srcBiasOffset = lay.biasOffset,
            .dstWeightHalfOff = cWOff,
            .dstBiasHalfOff = cBOff,
            .optWeightByteOff = cWOff * 2u,
            .useBias = netCfg.mlp.useBias ? 1u : 0u,
            .activation = static_cast<uint32_t>(lay.activation)
        };
        cWOff += padOut * padIn;
        cBOff += padOut;
    }

    impl->inlineSliceCount = static_cast<uint32_t>(slices.size());
    impl->inlinePaddedEncDim = cynnl::alignUp16(curOut);
    impl->inlineNumLayers = static_cast<uint32_t>(layers.size());
    impl->inlineCoopWeightHalfCount = cynnl::alignUp(cWOff, 32u);
    impl->inlineCoopBiasHalfCount = cynnl::alignUp(cBOff, 32u);

    if (auto s = allocHostInit(impl->inlineSlicesBuf, slices.data(), slices.size() * sizeof(GpuEncodingSliceDesc)); fail(s)) return s;
    if (auto s = allocHostInit(impl->inlineGridLevelsBuf, levels.data(), levels.size() * sizeof(GpuGridLevelDesc)); fail(s)) return s;
    if (auto s = allocHostInit(impl->inlineLayersBuf, layers.data(), layers.size() * sizeof(GpuLayerDesc)); fail(s)) return s;
    if (auto s = allocHostInit(impl->inlineCoopLayersBuf, impl->hostCoopLayers.data(), impl->hostCoopLayers.size() * sizeof(GpuCoopLayerMeta)); fail(s)) return s;

    const VkDeviceSize encBytes = std::max<VkDeviceSize>(16u, curParam * sizeof(float));
    const VkDeviceSize fp16Bytes = std::max<VkDeviceSize>(16u, cynnl::alignUp16(mlp.paramsPerNetwork()) * sizeof(uint16_t));
    if (auto s = allocDev(impl->inlineEncParamsBuf, encBytes); fail(s)) return s;
    if (auto s = allocDev(impl->inlineFp16ParamsBuf, fp16Bytes); fail(s)) return s;
    if (auto s = allocDev(impl->inlineCoopWeightsBuf, static_cast<VkDeviceSize>(impl->inlineCoopWeightHalfCount) * sizeof(uint16_t)); fail(s)) return s;
    if (auto s = allocDev(impl->inlineCoopBiasesBuf, static_cast<VkDeviceSize>(impl->inlineCoopBiasHalfCount) * sizeof(uint16_t)); fail(s)) return s;

    VkNrcSession session;
    session.impl_ = std::move(impl);
    return session;
}

// ===========================================================================
// 1. Frame Lifecycle & Buffers
// ===========================================================================
void VkNrcSession::recordBeginFrame(VkCommandBuffer cmd) {
    const auto& tbl = impl_->ctx->table();
    tbl.vkCmdFillBuffer(cmd, impl_->queryCountBuf.handle(), 0u, 16u, 0u);
    tbl.vkCmdFillBuffer(cmd, impl_->trainRecordCountBuf.handle(), 0u, 16u, 0u);
    tbl.vkCmdFillBuffer(cmd, impl_->trainVertexCountBuf.handle(), 0u, 16u, 0u);
    impl_->ctx->barrierTransferToCompute(cmd);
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
void VkNrcSession::recordResolveQueries(VkCommandBuffer cmd,
                                        cynnl::vk::BufferSlice hdrFramebuffer,
                                        uint32_t maxPixels,
                                        bool useEma,
                                        bool useAtomicAccum,
                                        cynnl::vk::VkTimestampProfiler* profiler,
                                        uint32_t tsBaseIdx) {
    const auto& tbl = impl_->ctx->table();
    impl_->writeTs(profiler, cmd, tsBaseIdx + 0u);

    // Build indirect dispatch for PrepareQueries & CompositeQueries (slot 0, wg=64)
    impl_->recordBuildIndirect(cmd, impl_->queryCountBuf.slice(), impl_->maxQueries, 64u, 0u);
    impl_->ctx->barrierComputeToIndirectAndCompute(cmd);

    // Pass 1: PrepareQueries (NrcQuery[] -> queryInBuf[N*16])
    {
        VkDescriptorSet ds = impl_->pipePrepareQueries.nextSet();
        const std::array<cynnl::vk::BufferSlice, 3> bufs = {
            impl_->queryBuf.slice(),
            impl_->queryCountBuf.slice(),
            impl_->queryInBuf.slice()
        };
        writeStorageDescriptors(*impl_->ctx, ds, bufs);

        PrepareQueriesPC pc{};
        pc.space = impl_->space;
        pc.maxQueries = impl_->maxQueries;

        tbl.vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, impl_->pipePrepareQueries.pipeline);
        tbl.vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, impl_->pipePrepareQueries.pipelineLayout,
                                    0u, 1u, &ds, 0u, nullptr);
        tbl.vkCmdPushConstants(cmd, impl_->pipePrepareQueries.pipelineLayout, VK_SHADER_STAGE_COMPUTE_BIT,
                               0u, sizeof(pc), &pc);
        tbl.vkCmdDispatchIndirect(cmd, impl_->indirectCmdBuf.handle(), 0u);
    }
    impl_->ctx->barrierComputeToCompute(cmd);
    impl_->writeTs(profiler, cmd, tsBaseIdx + 1u);

    // Pass 2: CyNNL Indirect Inference (single shot or chunked for 1080p/1440p VRAM safety)
    if (impl_->maxQueries <= impl_->inferChunkSize) {
        impl_->network.recordInferIndirect(cmd,
                                           impl_->queryInBuf.slice(),
                                           impl_->queryPredBuf.slice(),
                                           impl_->queryCountBuf.slice(),
                                           impl_->maxQueries,
                                           useEma,
                                           0u);
    } else {
        for (uint32_t off = 0u; off < impl_->maxQueries; off += impl_->inferChunkSize) {
            const uint32_t thisChunk = std::min(impl_->inferChunkSize, impl_->maxQueries - off);
            impl_->recordBuildChunkCount(cmd, impl_->queryCountBuf.slice(), impl_->maxQueries, off, thisChunk);
            impl_->ctx->barrierComputeToCompute(cmd);

            const VkDeviceSize inOffBytes = static_cast<VkDeviceSize>(off) * kNrcInputDim * sizeof(float);
            const VkDeviceSize inSzBytes = static_cast<VkDeviceSize>(thisChunk) * kNrcInputDim * sizeof(float);
            const VkDeviceSize outOffBytes = static_cast<VkDeviceSize>(off) * kNrcOutputDim * sizeof(float);
            const VkDeviceSize outSzBytes = static_cast<VkDeviceSize>(thisChunk) * kNrcOutputDim * sizeof(float);

            impl_->network.recordInferIndirect(cmd,
                                               impl_->queryInBuf.slice(inOffBytes, inSzBytes),
                                               impl_->queryPredBuf.slice(outOffBytes, outSzBytes),
                                               impl_->chunkCountBuf.slice(),
                                               thisChunk,
                                               useEma,
                                               0u);
            impl_->ctx->barrierComputeToCompute(cmd);
        }
    }
    impl_->ctx->barrierComputeToCompute(cmd);
    impl_->writeTs(profiler, cmd, tsBaseIdx + 2u);

    // Pass 3: CompositeQueries (remodulate & accumulate into HDR framebuffer)
    {
        VkDescriptorSet ds = impl_->pipeCompositeQueries.nextSet();
        const std::array<cynnl::vk::BufferSlice, 4> bufs = {
            impl_->queryBuf.slice(),
            impl_->queryCountBuf.slice(),
            impl_->queryPredBuf.slice(),
            hdrFramebuffer
        };
        writeStorageDescriptors(*impl_->ctx, ds, bufs);

        CompositeQueriesPC pc{};
        pc.space = impl_->space;
        pc.maxQueries = impl_->maxQueries;
        pc.maxPixels = maxPixels;
        pc.useAtomicAccum = useAtomicAccum ? 1u : 0u;

        tbl.vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, impl_->pipeCompositeQueries.pipeline);
        tbl.vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, impl_->pipeCompositeQueries.pipelineLayout,
                                    0u, 1u, &ds, 0u, nullptr);
        tbl.vkCmdPushConstants(cmd, impl_->pipeCompositeQueries.pipelineLayout, VK_SHADER_STAGE_COMPUTE_BIT,
                               0u, sizeof(pc), &pc);
        tbl.vkCmdDispatchIndirect(cmd, impl_->indirectCmdBuf.handle(), 0u);
    }
    impl_->ctx->barrierComputeToCompute(cmd);
    impl_->writeTs(profiler, cmd, tsBaseIdx + 3u);
}

// ===========================================================================
// 3. Self-Training (Bootstrap + Backward Resolution + Multi-Step CyNNL Train)
// ===========================================================================
void VkNrcSession::recordResolveTrainingOnly(VkCommandBuffer cmd,
                                             bool allowBootstrap,
                                             cynnl::vk::VkTimestampProfiler* profiler,
                                             uint32_t tsBaseIdx) {
    const auto& tbl = impl_->ctx->table();
    impl_->writeTs(profiler, cmd, tsBaseIdx + 0u);

    // Zero internal training counters
    tbl.vkCmdFillBuffer(cmd, impl_->bootCountBuf.handle(), 0u, 16u, 0u);
    tbl.vkCmdFillBuffer(cmd, impl_->trainSampleCountBuf.handle(), 0u, 16u, 0u);
    impl_->ctx->barrierTransferToCompute(cmd);

    // Build indirect dispatch for trainRecordCount (slot 1 -> byte offset 16)
    impl_->recordBuildIndirect(cmd, impl_->trainRecordCountBuf.slice(), impl_->maxTrainRecords, 64u, 16u);
    impl_->ctx->barrierComputeToIndirectAndCompute(cmd);

    // Pass A: PrepareBootstrap
    {
        VkDescriptorSet ds = impl_->pipePrepareBootstrap.nextSet();
        const std::array<cynnl::vk::BufferSlice, 7> bufs = {
            impl_->trainRecordBuf.slice(),
            impl_->trainRecordCountBuf.slice(),
            impl_->trainVertexBuf.slice(),
            impl_->trainVertexCountBuf.slice(),
            impl_->recToBootBuf.slice(),
            impl_->bootInBuf.slice(),
            impl_->bootCountBuf.slice()
        };
        writeStorageDescriptors(*impl_->ctx, ds, bufs);

        PrepareBootstrapPC pc{};
        pc.space = impl_->space;
        pc.maxRecords = impl_->maxTrainRecords;
        pc.maxVertices = impl_->maxTrainVertices;
        pc.allowBootstrap = allowBootstrap ? 1u : 0u;

        tbl.vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, impl_->pipePrepareBootstrap.pipeline);
        tbl.vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, impl_->pipePrepareBootstrap.pipelineLayout,
                                    0u, 1u, &ds, 0u, nullptr);
        tbl.vkCmdPushConstants(cmd, impl_->pipePrepareBootstrap.pipelineLayout, VK_SHADER_STAGE_COMPUTE_BIT,
                               0u, sizeof(pc), &pc);
        tbl.vkCmdDispatchIndirect(cmd, impl_->indirectCmdBuf.handle(), 16u);
    }
    impl_->ctx->barrierComputeToCompute(cmd);

    // Pass B: Evaluate EMA cache on terminal bootstrap vertices (indirect -> 0 workgroups if bootCount == 0)
    if (allowBootstrap) {
        impl_->network.recordInferIndirect(cmd,
                                           impl_->bootInBuf.slice(),
                                           impl_->bootPredBuf.slice(),
                                           impl_->bootCountBuf.slice(),
                                           impl_->maxTrainRecords,
                                           /*useEmaWeights=*/true,
                                           0u);
        impl_->ctx->barrierComputeToCompute(cmd);
    }
    impl_->writeTs(profiler, cmd, tsBaseIdx + 1u);

    // Pass C: ResolveTrainingTargets (backward chain walk + demod + clamp HDR)
    {
        VkDescriptorSet ds = impl_->pipeResolveTraining.nextSet();
        const std::array<cynnl::vk::BufferSlice, 9> bufs = {
            impl_->trainRecordBuf.slice(),
            impl_->trainRecordCountBuf.slice(),
            impl_->trainVertexBuf.slice(),
            impl_->trainVertexCountBuf.slice(),
            impl_->recToBootBuf.slice(),
            impl_->bootPredBuf.slice(),
            impl_->trainInBuf.slice(),
            impl_->trainTgtBuf.slice(),
            impl_->trainSampleCountBuf.slice()
        };
        writeStorageDescriptors(*impl_->ctx, ds, bufs);

        ResolveTrainingPC pc{};
        pc.space = impl_->space;
        pc.maxRecords = impl_->maxTrainRecords;
        pc.maxVertices = impl_->maxTrainVertices;
        pc.maxTrainSamples = impl_->maxTrainVertices;

        tbl.vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, impl_->pipeResolveTraining.pipeline);
        tbl.vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, impl_->pipeResolveTraining.pipelineLayout,
                                    0u, 1u, &ds, 0u, nullptr);
        tbl.vkCmdPushConstants(cmd, impl_->pipeResolveTraining.pipelineLayout, VK_SHADER_STAGE_COMPUTE_BIT,
                               0u, sizeof(pc), &pc);
        tbl.vkCmdDispatchIndirect(cmd, impl_->indirectCmdBuf.handle(), 16u);
    }
    impl_->ctx->barrierComputeToCompute(cmd);
    impl_->writeTs(profiler, cmd, tsBaseIdx + 2u);
}

void VkNrcSession::recordTrain(VkCommandBuffer cmd,
                               uint32_t stepsOverride,
                               cynnl::vk::VkTimestampProfiler* profiler,
                               uint32_t tsBaseIdx) {
    const bool allowBootstrap = (impl_->totalTrainSteps >= impl_->cfg.bootstrapMinTrainSteps);
    recordResolveTrainingOnly(cmd, allowBootstrap, profiler, tsBaseIdx);

    const uint32_t steps = (stepsOverride > 0u) ? stepsOverride : impl_->cfg.trainStepsPerFrame;
    const uint32_t batchSize = impl_->cfg.trainBatchSize;
    const auto& tbl = impl_->ctx->table();

    for (uint32_t s = 0u; s < steps; ++s) {
        // PrepareTrainBatch: deterministic shuffle/slice up to batchSize samples
        {
            VkDescriptorSet ds = impl_->pipePrepareTrainBatch.nextSet();
            const std::array<cynnl::vk::BufferSlice, 6> bufs = {
                impl_->trainSampleCountBuf.slice(),
                impl_->trainInBuf.slice(),
                impl_->trainTgtBuf.slice(),
                impl_->batchInBuf.slice(),
                impl_->batchTgtBuf.slice(),
                impl_->batchCountBuf.slice()
            };
            writeStorageDescriptors(*impl_->ctx, ds, bufs);

            PrepareTrainBatchPC pc{};
            pc.maxTrainSamples = impl_->maxTrainVertices;
            pc.batchSize = batchSize;
            pc.stepSeed = wangHashCpu(static_cast<uint32_t>(impl_->frameIndex * 7919ull + s * 104729ull + 13u));
            pc.sequentialIfFits = (steps == 1u) ? 1u : 0u;

            tbl.vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, impl_->pipePrepareTrainBatch.pipeline);
            tbl.vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, impl_->pipePrepareTrainBatch.pipelineLayout,
                                        0u, 1u, &ds, 0u, nullptr);
            tbl.vkCmdPushConstants(cmd, impl_->pipePrepareTrainBatch.pipelineLayout, VK_SHADER_STAGE_COMPUTE_BIT,
                                   0u, sizeof(pc), &pc);
            tbl.vkCmdDispatch(cmd, (batchSize + 63u) / 64u, 1u, 1u);
        }
        impl_->ctx->barrierComputeToCompute(cmd);

        // CyNNL Online Training Step (Indirect, RelativeL2 + Adam + EMA + CoopWeight Sync)
        impl_->network.recordTrainStepIndirect(cmd,
                                               impl_->batchInBuf.slice(),
                                               impl_->batchTgtBuf.slice(),
                                               impl_->batchCountBuf.slice(),
                                               batchSize,
                                               0u);
        impl_->ctx->barrierComputeToCompute(cmd);
        ++impl_->totalTrainSteps;
    }

    ++impl_->frameIndex;
    impl_->writeTs(profiler, cmd, tsBaseIdx + 3u);
}

// ===========================================================================
// 4. Mode 2 — Inline Slang Weight Sync & Evaluation
// ===========================================================================
Status VkNrcSession::syncInlineWeights(VkQueue queue, VkCommandPool pool, bool useEma) {
    auto cpuRes = CpuNrcSession::create(impl_->cfg);
    if (!cpuRes.ok()) {
        return cpuRes.status();
    }
    auto& cpuNet = cpuRes.value().network();
    if (auto s = impl_->network.downloadToCpu(queue, pool, cpuNet); !s.ok()) {
        return s;
    }

    const auto& srcMlpFp32 = (useEma && impl_->cfg.enableEma) ? cpuNet.mlpEmaParams() : cpuNet.mlpMasterParams();
    const auto& srcMlpFp16 = (useEma && impl_->cfg.enableEma) ? cpuNet.mlpEmaFp16Params() : cpuNet.mlpFp16Params();
    const auto& srcEnc = (useEma && impl_->cfg.enableEma) ? cpuNet.encEmaParams() : cpuNet.encMasterParams();

    // Build padded RowMajor FP16 CoopVec weight/bias buffers matching cynnl_coopvec.slang
    std::vector<uint16_t> coopWeights(impl_->inlineCoopWeightHalfCount, 0u);
    std::vector<uint16_t> coopBiases(impl_->inlineCoopBiasHalfCount, 0u);

    for (const auto& lm : impl_->hostCoopLayers) {
        for (uint32_t o = 0u; o < lm.outDim; ++o) {
            for (uint32_t i = 0u; i < lm.inDim; ++i) {
                const float w = srcMlpFp32[lm.srcWeightOffset + o * lm.inDim + i];
                coopWeights[lm.dstWeightHalfOff + o * lm.paddedIn + i] = cynnl::floatToHalfBits(w);
            }
            if (lm.useBias != 0u) {
                const float b = srcMlpFp32[lm.srcBiasOffset + o];
                coopBiases[lm.dstBiasHalfOff + o] = cynnl::floatToHalfBits(b);
            }
        }
    }

    auto uploadBuf = [&](const cynnl::vk::GpuBuffer& dst, const void* data, VkDeviceSize bytes) -> Status {
        if (bytes == 0u) return Status::success();
        auto stgRes = cynnl::vk::GpuBuffer::create(
            *impl_->ctx, bytes, VK_BUFFER_USAGE_TRANSFER_SRC_BIT,
            VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT);
        if (!stgRes.ok()) return stgRes.status();
        auto stg = std::move(stgRes.value());
        if (auto st = stg.uploadHost(data, bytes); !st.ok()) return st;

        return cynnl::vk::submitOneShot(*impl_->ctx, queue, pool, [&](VkCommandBuffer cmd) {
            VkBufferCopy cp{0u, 0u, bytes};
            impl_->ctx->table().vkCmdCopyBuffer(cmd, stg.handle(), dst.handle(), 1u, &cp);
        });
    };

    if (!srcEnc.empty()) {
        if (auto s = uploadBuf(impl_->inlineEncParamsBuf, srcEnc.data(), srcEnc.size() * sizeof(float)); !s.ok()) {
            return s;
        }
    }
    if (!srcMlpFp16.empty()) {
        if (auto s = uploadBuf(impl_->inlineFp16ParamsBuf, srcMlpFp16.data(), srcMlpFp16.size() * sizeof(uint16_t)); !s.ok()) {
            return s;
        }
    }
    if (auto s = uploadBuf(impl_->inlineCoopWeightsBuf, coopWeights.data(), coopWeights.size() * sizeof(uint16_t)); !s.ok()) {
        return s;
    }
    if (auto s = uploadBuf(impl_->inlineCoopBiasesBuf, coopBiases.data(), coopBiases.size() * sizeof(uint16_t)); !s.ok()) {
        return s;
    }

    impl_->inlineWeightsReady = true;
    return Status::success();
}

InlineWeightBuffers VkNrcSession::inlineWeights() const noexcept {
    InlineWeightBuffers w{};
    w.slices = impl_->inlineSlicesBuf.slice();
    w.gridLevels = impl_->inlineGridLevelsBuf.slice();
    w.encParams = impl_->inlineEncParamsBuf.slice();
    w.layers = impl_->inlineLayersBuf.slice();
    w.fp16Params = impl_->inlineFp16ParamsBuf.slice();
    w.coopLayers = impl_->inlineCoopLayersBuf.slice();
    w.coopWeights = impl_->inlineCoopWeightsBuf.slice();
    w.coopBiases = impl_->inlineCoopBiasesBuf.slice();
    w.sliceCount = impl_->inlineSliceCount;
    w.paddedEncDim = impl_->inlinePaddedEncDim;
    w.numLayers = impl_->inlineNumLayers;
    w.hiddenWidth = impl_->network.config().mlp.hiddenWidth;
    w.useCoopVecOptimalLayout = false;
    w.valid = impl_->inlineWeightsReady;
    return w;
}

void VkNrcSession::recordInlineEval(VkCommandBuffer cmd,
                                    cynnl::vk::BufferSlice samplesBuf,
                                    cynnl::vk::BufferSlice outRadBuf,
                                    uint32_t sampleCount,
                                    bool preferCoopVec) {
    if (sampleCount == 0u || !impl_->inlineWeightsReady) {
        return;
    }
    const auto& tbl = impl_->ctx->table();
    const auto& mlpCfg = impl_->network.config().mlp;

    if (preferCoopVec && impl_->supportsInlineCoopVec) {
        VkDescriptorSet ds = impl_->pipeInlineCoopVec.nextSet();
        const std::array<cynnl::vk::BufferSlice, 8> bufs = {
            samplesBuf,
            impl_->inlineSlicesBuf.slice(),
            impl_->inlineGridLevelsBuf.slice(),
            impl_->inlineEncParamsBuf.slice(),
            impl_->inlineCoopLayersBuf.slice(),
            impl_->inlineCoopWeightsBuf.slice(),
            impl_->inlineCoopBiasesBuf.slice(),
            outRadBuf
        };
        writeStorageDescriptors(*impl_->ctx, ds, bufs);

        InlineEvalCoopVecPC pc{};
        pc.space = impl_->space;
        pc.sampleCount = sampleCount;
        pc.sliceCount = impl_->inlineSliceCount;
        pc.paddedEncDim = impl_->inlinePaddedEncDim;
        pc.numLayers = impl_->inlineNumLayers;
        pc.hiddenWidth = mlpCfg.hiddenWidth;
        pc.useOptimalLayout = 0u; // RowMajor mirror
        pc.leakyAlpha = mlpCfg.leakyReluAlpha;
        pc.softplusBeta = mlpCfg.softplusBeta;
        pc.safeExpMaxLog = mlpCfg.safeExpMaxLog;

        tbl.vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, impl_->pipeInlineCoopVec.pipeline);
        tbl.vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, impl_->pipeInlineCoopVec.pipelineLayout,
                                    0u, 1u, &ds, 0u, nullptr);
        tbl.vkCmdPushConstants(cmd, impl_->pipeInlineCoopVec.pipelineLayout, VK_SHADER_STAGE_COMPUTE_BIT,
                               0u, sizeof(pc), &pc);
        tbl.vkCmdDispatch(cmd, (sampleCount + 63u) / 64u, 1u, 1u);
        return;
    }

    VkDescriptorSet ds = impl_->pipeInlineFp16.nextSet();
    const std::array<cynnl::vk::BufferSlice, 7> bufs = {
        samplesBuf,
        impl_->inlineSlicesBuf.slice(),
        impl_->inlineGridLevelsBuf.slice(),
        impl_->inlineEncParamsBuf.slice(),
        impl_->inlineLayersBuf.slice(),
        impl_->inlineFp16ParamsBuf.slice(),
        outRadBuf
    };
    writeStorageDescriptors(*impl_->ctx, ds, bufs);

    InlineEvalPC pc{};
    pc.space = impl_->space;
    pc.sampleCount = sampleCount;
    pc.sliceCount = impl_->inlineSliceCount;
    pc.paddedEncDim = impl_->inlinePaddedEncDim;
    pc.numLayers = impl_->inlineNumLayers;
    pc.leakyAlpha = mlpCfg.leakyReluAlpha;
    pc.softplusBeta = mlpCfg.softplusBeta;
    pc.safeExpMaxLog = mlpCfg.safeExpMaxLog;

    tbl.vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, impl_->pipeInlineFp16.pipeline);
    tbl.vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, impl_->pipeInlineFp16.pipelineLayout,
                                0u, 1u, &ds, 0u, nullptr);
    tbl.vkCmdPushConstants(cmd, impl_->pipeInlineFp16.pipelineLayout, VK_SHADER_STAGE_COMPUTE_BIT,
                           0u, sizeof(pc), &pc);
    tbl.vkCmdDispatch(cmd, (sampleCount + 63u) / 64u, 1u, 1u);
}

// ===========================================================================
// 5. Mode 3 — Raster GI (Full / Half / Quarter + Edge-Aware Bilateral Upsample)
// ===========================================================================
void VkNrcSession::recordRasterGi(VkCommandBuffer cmd,
                                  const RasterGiInputs& gbuf,
                                  cynnl::vk::BufferSlice indirectGiOut,
                                  bool useEma,
                                  cynnl::vk::VkTimestampProfiler* profiler,
                                  uint32_t tsBaseIdx) {
    if (gbuf.width == 0u || gbuf.height == 0u) {
        return;
    }

    const uint32_t div = std::max<uint32_t>(1u, static_cast<uint32_t>(gbuf.resolution));
    const uint32_t lowW = (gbuf.width + div - 1u) / div;
    const uint32_t lowH = (gbuf.height + div - 1u) / div;
    const uint32_t lowPixels = std::min(lowW * lowH, impl_->maxRasterPixels);

    const auto& tbl = impl_->ctx->table();
    impl_->writeTs(profiler, cmd, tsBaseIdx + 0u);

    // Pass A: RasterGiQuery (pack G-Buffer at Full/Half/Quarter resolution)
    {
        VkDescriptorSet ds = impl_->pipeRasterGiQuery.nextSet();
        const std::array<cynnl::vk::BufferSlice, 5> bufs = {
            gbuf.gbufferPosRough,
            gbuf.gbufferNormalValid,
            gbuf.gbufferDiffuseDepth,
            gbuf.gbufferSpecular,
            impl_->rasterInBuf.slice()
        };
        writeStorageDescriptors(*impl_->ctx, ds, bufs);

        RasterGiQueryPC pc{};
        pc.space = impl_->space;
        gbuf.cameraPos.storeTo(pc.cameraPos);
        pc.fullWidth = gbuf.width;
        pc.fullHeight = gbuf.height;
        pc.lowWidth = lowW;
        pc.lowHeight = lowH;
        pc.resDivisor = div;

        tbl.vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, impl_->pipeRasterGiQuery.pipeline);
        tbl.vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, impl_->pipeRasterGiQuery.pipelineLayout,
                                    0u, 1u, &ds, 0u, nullptr);
        tbl.vkCmdPushConstants(cmd, impl_->pipeRasterGiQuery.pipelineLayout, VK_SHADER_STAGE_COMPUTE_BIT,
                               0u, sizeof(pc), &pc);
        tbl.vkCmdDispatch(cmd, (lowW + 7u) / 8u, (lowH + 7u) / 8u, 1u);
    }
    impl_->ctx->barrierComputeToCompute(cmd);
    impl_->writeTs(profiler, cmd, tsBaseIdx + 1u);

    // Pass B: CyNNL Batched Inference (EMA weights, automatically chunked to fit VRAM budget)
    for (uint32_t off = 0u; off < lowPixels; off += impl_->inferChunkSize) {
        const uint32_t chunkCount = std::min(impl_->inferChunkSize, lowPixels - off);
        const VkDeviceSize inOffBytes = static_cast<VkDeviceSize>(off) * kNrcInputDim * sizeof(float);
        const VkDeviceSize inSzBytes = static_cast<VkDeviceSize>(chunkCount) * kNrcInputDim * sizeof(float);
        const VkDeviceSize outOffBytes = static_cast<VkDeviceSize>(off) * kNrcOutputDim * sizeof(float);
        const VkDeviceSize outSzBytes = static_cast<VkDeviceSize>(chunkCount) * kNrcOutputDim * sizeof(float);

        impl_->network.recordInfer(cmd,
                                   impl_->rasterInBuf.slice(inOffBytes, inSzBytes),
                                   impl_->rasterPredBuf.slice(outOffBytes, outSzBytes),
                                   chunkCount,
                                   useEma,
                                   0u);
        impl_->ctx->barrierComputeToCompute(cmd);
    }
    impl_->writeTs(profiler, cmd, tsBaseIdx + 2u);

    // Pass C: RasterGiUpsample (Full-res remodulation or Half/Quarter bilateral upsample + full-res remodulation)
    {
        VkDescriptorSet ds = impl_->pipeRasterGiUpsample.nextSet();
        const std::array<cynnl::vk::BufferSlice, 5> bufs = {
            gbuf.gbufferNormalValid,
            gbuf.gbufferDiffuseDepth,
            gbuf.gbufferSpecular,
            impl_->rasterPredBuf.slice(),
            indirectGiOut
        };
        writeStorageDescriptors(*impl_->ctx, ds, bufs);

        RasterGiUpsamplePC pc{};
        pc.space = impl_->space;
        pc.fullWidth = gbuf.width;
        pc.fullHeight = gbuf.height;
        pc.lowWidth = lowW;
        pc.lowHeight = lowH;
        pc.resDivisor = div;
        pc.bilateralDepthSigma = gbuf.bilateralDepthSigma;
        pc.bilateralNormalPow = gbuf.bilateralNormalPower;

        tbl.vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, impl_->pipeRasterGiUpsample.pipeline);
        tbl.vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, impl_->pipeRasterGiUpsample.pipelineLayout,
                                    0u, 1u, &ds, 0u, nullptr);
        tbl.vkCmdPushConstants(cmd, impl_->pipeRasterGiUpsample.pipelineLayout, VK_SHADER_STAGE_COMPUTE_BIT,
                               0u, sizeof(pc), &pc);
        tbl.vkCmdDispatch(cmd, (gbuf.width + 7u) / 8u, (gbuf.height + 7u) / 8u, 1u);
    }
    impl_->ctx->barrierComputeToCompute(cmd);
    impl_->writeTs(profiler, cmd, tsBaseIdx + 3u);
}

// ===========================================================================
// 6. Sync, Reset & Inspection
// ===========================================================================
Status VkNrcSession::uploadFromCpu(VkQueue queue, VkCommandPool pool, const CpuNrcSession& cpu) {
    impl_->space = cpu.spaceParams();
    impl_->frameIndex = cpu.frameIndex();
    impl_->totalTrainSteps = cpu.totalTrainSteps();
    impl_->inlineWeightsReady = false;
    return impl_->network.uploadFromCpu(queue, pool, cpu.network());
}

Status VkNrcSession::downloadToCpu(VkQueue queue, VkCommandPool pool, CpuNrcSession& cpu) const {
    return impl_->network.downloadToCpu(queue, pool, cpu.network());
}

Status VkNrcSession::resetCache(VkQueue queue, VkCommandPool pool, uint64_t newSeed) {
    if (newSeed != 0ull) {
        impl_->cfg.seed = newSeed;
    }
    auto freshCpu = CpuNrcSession::create(impl_->cfg);
    if (!freshCpu.ok()) {
        return freshCpu.status();
    }
    impl_->frameIndex = 0ull;
    impl_->totalTrainSteps = 0ull;
    impl_->inlineWeightsReady = false;
    return impl_->network.uploadFromCpu(queue, pool, freshCpu.value().network());
}

Result<float> VkNrcSession::readLastLoss(VkQueue queue, VkCommandPool pool) const {
    return impl_->network.readLastLoss(queue, pool);
}

void VkNrcSession::setSpaceParams(const NrcSpaceParams& params) noexcept {
    impl_->space = params;
}

const cynnl::vk::VkNetwork& VkNrcSession::network() const noexcept { return impl_->network; }
const NrcConfig& VkNrcSession::config() const noexcept { return impl_->cfg; }
const NrcSpaceParams& VkNrcSession::spaceParams() const noexcept { return impl_->space; }
uint64_t VkNrcSession::frameIndex() const noexcept { return impl_->frameIndex; }
uint64_t VkNrcSession::totalTrainSteps() const noexcept { return impl_->totalTrainSteps; }
bool VkNrcSession::supportsInlineCoopVec() const noexcept { return impl_->supportsInlineCoopVec; }

} // namespace cynrc::vk

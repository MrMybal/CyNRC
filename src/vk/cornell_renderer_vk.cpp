// Copyright (c) 2026 CyNRC Contributors
// SPDX-License-Identifier: MIT

#include "cynrc/vk/cornell_renderer.hpp"

#include "cornell_gbuffer_spv.hpp"
#include "cornell_pathtrace_nrc_spv.hpp"
#include "cornell_pathtrace_ref_spv.hpp"

#include <algorithm>
#include <array>
#include <span>

namespace cynrc::vk {

namespace {

constexpr uint32_t kCornellDescRing = 32u;

struct CornellGpuParams {
    float lightCenter[3];
    float lightHalfSizeX;

    float lightEmission[3];
    float lightHalfSizeZ;

    uint32_t width;
    uint32_t height;
    uint32_t frameIndex;
    uint32_t sppOffset;

    uint32_t sppCount;
    uint32_t maxBounces;
    uint32_t checkerboardCells;
    uint32_t flags;

    uint32_t trainPixelStride;
    uint32_t maxRenderBounces;
    uint32_t maxSuffixBounces;
    uint32_t maxQueries;

    uint32_t maxTrainRecords;
    uint32_t maxTrainVertices;
    float spreadTerminationC;
    float trainSpreadTerminationC;
};
static_assert(sizeof(CornellGpuParams) == 96);

struct PipelineObj {
    VkDescriptorSetLayout descLayout = VK_NULL_HANDLE;
    VkPipelineLayout pipeLayout = VK_NULL_HANDLE;
    VkPipeline pipeline = VK_NULL_HANDLE;
    std::array<VkDescriptorSet, kCornellDescRing> sets{};
    uint32_t nextIdx = 0u;

    VkDescriptorSet nextSet() noexcept {
        VkDescriptorSet s = sets[nextIdx];
        nextIdx = (nextIdx + 1u) % kCornellDescRing;
        return s;
    }

    void destroy(const cynnl::vk::VkContext& ctx) noexcept {
        const auto& tbl = ctx.table();
        if (pipeline != VK_NULL_HANDLE) { tbl.vkDestroyPipeline(ctx.device(), pipeline, nullptr); pipeline = VK_NULL_HANDLE; }
        if (pipeLayout != VK_NULL_HANDLE) { tbl.vkDestroyPipelineLayout(ctx.device(), pipeLayout, nullptr); pipeLayout = VK_NULL_HANDLE; }
        if (descLayout != VK_NULL_HANDLE) { tbl.vkDestroyDescriptorSetLayout(ctx.device(), descLayout, nullptr); descLayout = VK_NULL_HANDLE; }
    }
};

Status createPipeline(const cynnl::vk::VkContext& ctx,
                      VkDescriptorPool pool,
                      std::span<const uint32_t> spv,
                      const char* entry,
                      uint32_t bindingCount,
                      PipelineObj& out) {
    const auto& tbl = ctx.table();
    std::vector<VkDescriptorSetLayoutBinding> bindings(bindingCount);
    for (uint32_t i = 0u; i < bindingCount; ++i) {
        bindings[i].binding = i;
        bindings[i].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
        bindings[i].descriptorCount = 1u;
        bindings[i].stageFlags = VK_SHADER_STAGE_COMPUTE_BIT;
    }

    VkDescriptorSetLayoutCreateInfo dslci{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO};
    dslci.bindingCount = bindingCount;
    dslci.pBindings = bindings.data();
    if (tbl.vkCreateDescriptorSetLayout(ctx.device(), &dslci, nullptr, &out.descLayout) != VK_SUCCESS) {
        return Status::error(StatusCode::IoError, "VkCornellRenderer: vkCreateDescriptorSetLayout failed");
    }

    VkPushConstantRange pcr{VK_SHADER_STAGE_COMPUTE_BIT, 0u, sizeof(CornellGpuParams)};
    VkPipelineLayoutCreateInfo plci{VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO};
    plci.setLayoutCount = 1u;
    plci.pSetLayouts = &out.descLayout;
    plci.pushConstantRangeCount = 1u;
    plci.pPushConstantRanges = &pcr;
    if (tbl.vkCreatePipelineLayout(ctx.device(), &plci, nullptr, &out.pipeLayout) != VK_SUCCESS) {
        return Status::error(StatusCode::IoError, "VkCornellRenderer: vkCreatePipelineLayout failed");
    }

    VkShaderModuleCreateInfo smci{VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO};
    smci.codeSize = spv.size() * sizeof(uint32_t);
    smci.pCode = spv.data();
    VkShaderModule mod = VK_NULL_HANDLE;
    if (tbl.vkCreateShaderModule(ctx.device(), &smci, nullptr, &mod) != VK_SUCCESS) {
        return Status::error(StatusCode::IoError, "VkCornellRenderer: vkCreateShaderModule failed");
    }

    VkPipelineShaderStageCreateInfo stg{VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO};
    stg.stage = VK_SHADER_STAGE_COMPUTE_BIT;
    stg.module = mod;
    stg.pName = entry;

    VkComputePipelineCreateInfo cpci{VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO};
    cpci.stage = stg;
    cpci.layout = out.pipeLayout;
    const VkResult res = tbl.vkCreateComputePipelines(ctx.device(), VK_NULL_HANDLE, 1u, &cpci, nullptr, &out.pipeline);
    tbl.vkDestroyShaderModule(ctx.device(), mod, nullptr);
    if (res != VK_SUCCESS) {
        return Status::error(StatusCode::IoError, std::string("VkCornellRenderer: pipeline failed for ") + entry);
    }

    std::array<VkDescriptorSetLayout, kCornellDescRing> layouts{};
    layouts.fill(out.descLayout);
    VkDescriptorSetAllocateInfo dsai{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO};
    dsai.descriptorPool = pool;
    dsai.descriptorSetCount = kCornellDescRing;
    dsai.pSetLayouts = layouts.data();
    if (tbl.vkAllocateDescriptorSets(ctx.device(), &dsai, out.sets.data()) != VK_SUCCESS) {
        return Status::error(StatusCode::IoError, "VkCornellRenderer: vkAllocateDescriptorSets failed");
    }
    return Status::success();
}

void writeDescs(const cynnl::vk::VkContext& ctx,
                VkDescriptorSet set,
                std::span<const cynnl::vk::BufferSlice> bufs) {
    std::array<VkDescriptorBufferInfo, 8> infos{};
    std::array<VkWriteDescriptorSet, 8> writes{};
    for (size_t i = 0; i < bufs.size(); ++i) {
        infos[i] = {bufs[i].buffer, bufs[i].offset, bufs[i].size};
        writes[i] = VkWriteDescriptorSet{VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET};
        writes[i].dstSet = set;
        writes[i].dstBinding = static_cast<uint32_t>(i);
        writes[i].descriptorCount = 1u;
        writes[i].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
        writes[i].pBufferInfo = &infos[i];
    }
    ctx.table().vkUpdateDescriptorSets(ctx.device(), static_cast<uint32_t>(bufs.size()),
                                       writes.data(), 0u, nullptr);
}

CornellGpuParams makeBaseParams(const CornellSceneParams& scene, uint32_t w, uint32_t h, uint32_t frameIdx) noexcept {
    CornellGpuParams p{};
    scene.light.center.storeTo(p.lightCenter);
    p.lightHalfSizeX = scene.light.halfSizeX;
    scene.light.emission.storeTo(p.lightEmission);
    p.lightHalfSizeZ = scene.light.halfSizeZ;
    p.width = w;
    p.height = h;
    p.frameIndex = frameIdx;
    p.checkerboardCells = scene.checkerboardCells;
    p.flags = scene.enableCheckerboard ? 1u : 0u;
    return p;
}

} // namespace

struct VkCornellRenderer::Impl {
    const cynnl::vk::VkContext* ctx = nullptr;
    uint32_t width = 0u;
    uint32_t height = 0u;
    uint32_t pixelCount = 0u;

    VkDescriptorPool descPool = VK_NULL_HANDLE;
    PipelineObj pipeRef;
    PipelineObj pipeNrc;
    PipelineObj pipeGbuf;

    cynnl::vk::GpuBuffer hdrFb;
    cynnl::vk::GpuBuffer gPosRough;
    cynnl::vk::GpuBuffer gNormalValid;
    cynnl::vk::GpuBuffer gDiffuseDepth;
    cynnl::vk::GpuBuffer gSpecular;
    cynnl::vk::GpuBuffer gDirectLighting;
    cynnl::vk::GpuBuffer indirectGiOut;
    cynnl::vk::GpuBuffer readbackStaging;

    ~Impl() {
        if (ctx == nullptr) return;
        pipeRef.destroy(*ctx);
        pipeNrc.destroy(*ctx);
        pipeGbuf.destroy(*ctx);
        if (descPool != VK_NULL_HANDLE) {
            ctx->table().vkDestroyDescriptorPool(ctx->device(), descPool, nullptr);
            descPool = VK_NULL_HANDLE;
        }
    }

    Result<std::vector<Vec3>> downloadFloat4Image(VkQueue queue, VkCommandPool pool,
                                                  const cynnl::vk::GpuBuffer& src,
                                                  bool divideByAlpha) const {
        const VkDeviceSize bytes = static_cast<VkDeviceSize>(pixelCount) * 4u * sizeof(float);
        if (auto st = cynnl::vk::submitOneShot(*ctx, queue, pool, [&](VkCommandBuffer cmd) {
            VkBufferCopy cp{0u, 0u, bytes};
            ctx->table().vkCmdCopyBuffer(cmd, src.handle(), readbackStaging.handle(), 1u, &cp);
        }); !st.ok()) {
            return st;
        }
        std::vector<float> raw(static_cast<size_t>(pixelCount) * 4u, 0.0f);
        if (auto st = readbackStaging.downloadHost(raw.data(), bytes); !st.ok()) {
            return st;
        }
        std::vector<Vec3> img(pixelCount);
        for (uint32_t i = 0u; i < pixelCount; ++i) {
            const float invW = (divideByAlpha && raw[i * 4u + 3u] > 0.0f) ? (1.0f / raw[i * 4u + 3u]) : 1.0f;
            img[i] = Vec3(raw[i * 4u + 0u] * invW, raw[i * 4u + 1u] * invW, raw[i * 4u + 2u] * invW);
        }
        return img;
    }
};

VkCornellRenderer::VkCornellRenderer() = default;
VkCornellRenderer::~VkCornellRenderer() = default;
VkCornellRenderer::VkCornellRenderer(VkCornellRenderer&&) noexcept = default;
VkCornellRenderer& VkCornellRenderer::operator=(VkCornellRenderer&&) noexcept = default;

Result<VkCornellRenderer> VkCornellRenderer::create(const cynnl::vk::VkContext& ctx,
                                                    uint32_t width,
                                                    uint32_t height) {
    if (width == 0u || height == 0u) {
        return Status::error(StatusCode::InvalidArgument, "VkCornellRenderer width/height must be > 0");
    }

    auto impl = std::make_unique<Impl>();
    impl->ctx = &ctx;
    impl->width = width;
    impl->height = height;
    impl->pixelCount = width * height;

    const uint32_t maxSets = 3u * kCornellDescRing;
    VkDescriptorPoolSize poolSz{VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, maxSets * 8u};
    VkDescriptorPoolCreateInfo dpci{VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO};
    dpci.maxSets = maxSets;
    dpci.poolSizeCount = 1u;
    dpci.pPoolSizes = &poolSz;
    if (ctx.table().vkCreateDescriptorPool(ctx.device(), &dpci, nullptr, &impl->descPool) != VK_SUCCESS) {
        return Status::error(StatusCode::IoError, "VkCornellRenderer: vkCreateDescriptorPool failed");
    }

    if (auto s = createPipeline(ctx, impl->descPool, shaders::getCornellPathtraceRefSpv(),
                                "mainCornellReference", 1u, impl->pipeRef); !s.ok()) return s;
    if (auto s = createPipeline(ctx, impl->descPool, shaders::getCornellPathtraceNrcSpv(),
                                "mainCornellPathTraceNrc", 7u, impl->pipeNrc); !s.ok()) return s;
    if (auto s = createPipeline(ctx, impl->descPool, shaders::getCornellGbufferSpv(),
                                "mainCornellGBuffer", 5u, impl->pipeGbuf); !s.ok()) return s;

    const VkDeviceSize imgBytes = static_cast<VkDeviceSize>(impl->pixelCount) * 4u * sizeof(float);
    constexpr VkBufferUsageFlags kStorage =
        VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_SRC_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT;

    auto allocDev = [&](cynnl::vk::GpuBuffer& dst) -> Status {
        auto r = cynnl::vk::GpuBuffer::create(ctx, imgBytes, kStorage, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);
        if (!r.ok()) return r.status();
        dst = std::move(r.value());
        return Status::success();
    };

    if (auto s = allocDev(impl->hdrFb); !s.ok()) return s;
    if (auto s = allocDev(impl->gPosRough); !s.ok()) return s;
    if (auto s = allocDev(impl->gNormalValid); !s.ok()) return s;
    if (auto s = allocDev(impl->gDiffuseDepth); !s.ok()) return s;
    if (auto s = allocDev(impl->gSpecular); !s.ok()) return s;
    if (auto s = allocDev(impl->gDirectLighting); !s.ok()) return s;
    if (auto s = allocDev(impl->indirectGiOut); !s.ok()) return s;

    auto stgRes = cynnl::vk::GpuBuffer::create(
        ctx, imgBytes, VK_BUFFER_USAGE_TRANSFER_DST_BIT,
        VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT);
    if (!stgRes.ok()) return stgRes.status();
    impl->readbackStaging = std::move(stgRes.value());

    VkCornellRenderer renderer;
    renderer.impl_ = std::move(impl);
    return renderer;
}

void VkCornellRenderer::recordPathTraceNrc(VkCommandBuffer cmd,
                                           const CornellSceneParams& scene,
                                           VkNrcSession& session,
                                           uint32_t frameIndex,
                                           uint32_t spp,
                                           uint32_t trainPixelStride,
                                           bool runTraining,
                                           bool forceFirstBounce,
                                           bool resetAccum) {
    VkDescriptorSet ds = impl_->pipeNrc.nextSet();
    const std::array<cynnl::vk::BufferSlice, 7> bufs = {
        impl_->hdrFb.slice(),
        session.queryBuffer(),
        session.queryCountBuffer(),
        session.trainRecordBuffer(),
        session.trainRecordCountBuffer(),
        session.trainVertexBuffer(),
        session.trainVertexCountBuffer()
    };
    writeDescs(*impl_->ctx, ds, bufs);

    CornellGpuParams pc = makeBaseParams(scene, impl_->width, impl_->height, frameIndex);
    pc.sppOffset = 0u;
    pc.sppCount = std::max(spp, 1u);
    pc.maxBounces = 8u;
    if (resetAccum) pc.flags |= 2u;
    if (runTraining) pc.flags |= 8u;
    if (forceFirstBounce) pc.flags |= 16u;
    pc.trainPixelStride = std::max(trainPixelStride, 1u);
    pc.maxRenderBounces = 2u;
    pc.maxSuffixBounces = session.config().maxSuffixBounces;
    pc.maxQueries = static_cast<uint32_t>(session.queryBuffer().size / sizeof(NrcQuery));
    pc.maxTrainRecords = static_cast<uint32_t>(session.trainRecordBuffer().size / sizeof(NrcTrainRecord));
    pc.maxTrainVertices = static_cast<uint32_t>(session.trainVertexBuffer().size / sizeof(NrcTrainVertex));
    pc.spreadTerminationC = session.config().spreadTerminationC;
    pc.trainSpreadTerminationC = session.config().trainSpreadTerminationC;

    const auto& tbl = impl_->ctx->table();
    tbl.vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, impl_->pipeNrc.pipeline);
    tbl.vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, impl_->pipeNrc.pipeLayout, 0u, 1u, &ds, 0u, nullptr);
    tbl.vkCmdPushConstants(cmd, impl_->pipeNrc.pipeLayout, VK_SHADER_STAGE_COMPUTE_BIT, 0u, sizeof(pc), &pc);
    tbl.vkCmdDispatch(cmd, (impl_->width + 7u) / 8u, (impl_->height + 7u) / 8u, 1u);
    impl_->ctx->barrierComputeToCompute(cmd);
}

void VkCornellRenderer::recordGenerateGBuffer(VkCommandBuffer cmd,
                                              const CornellSceneParams& scene,
                                              uint32_t frameIndex) {
    VkDescriptorSet ds = impl_->pipeGbuf.nextSet();
    const std::array<cynnl::vk::BufferSlice, 5> bufs = {
        impl_->gPosRough.slice(),
        impl_->gNormalValid.slice(),
        impl_->gDiffuseDepth.slice(),
        impl_->gSpecular.slice(),
        impl_->gDirectLighting.slice()
    };
    writeDescs(*impl_->ctx, ds, bufs);

    CornellGpuParams pc = makeBaseParams(scene, impl_->width, impl_->height, frameIndex);
    const auto& tbl = impl_->ctx->table();
    tbl.vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, impl_->pipeGbuf.pipeline);
    tbl.vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, impl_->pipeGbuf.pipeLayout, 0u, 1u, &ds, 0u, nullptr);
    tbl.vkCmdPushConstants(cmd, impl_->pipeGbuf.pipeLayout, VK_SHADER_STAGE_COMPUTE_BIT, 0u, sizeof(pc), &pc);
    tbl.vkCmdDispatch(cmd, (impl_->width + 7u) / 8u, (impl_->height + 7u) / 8u, 1u);
    impl_->ctx->barrierComputeToCompute(cmd);
}

Result<std::vector<Vec3>> VkCornellRenderer::renderReference(VkQueue queue,
                                                             VkCommandPool pool,
                                                             const CornellSceneParams& scene,
                                                             uint32_t totalSpp,
                                                             uint32_t maxBounces,
                                                             bool indirectOnly,
                                                             bool centerPrimary,
                                                             uint32_t frameSeed) {
    constexpr uint32_t kChunkSpp = 32u;
    for (uint32_t done = 0u; done < totalSpp; done += kChunkSpp) {
        const uint32_t thisSpp = std::min(kChunkSpp, totalSpp - done);
        auto st = cynnl::vk::submitOneShot(*impl_->ctx, queue, pool, [&](VkCommandBuffer cmd) {
            VkDescriptorSet ds = impl_->pipeRef.nextSet();
            const std::array<cynnl::vk::BufferSlice, 1> bufs = {impl_->hdrFb.slice()};
            writeDescs(*impl_->ctx, ds, bufs);

            CornellGpuParams pc = makeBaseParams(scene, impl_->width, impl_->height, frameSeed);
            pc.sppOffset = done;
            pc.sppCount = thisSpp;
            pc.maxBounces = maxBounces;
            if (done == 0u) pc.flags |= 2u;       // resetAccum
            if (indirectOnly) pc.flags |= 4u;     // indirectOnlyRef
            if (centerPrimary) pc.flags |= 32u;   // center-aligned primary ray (for G-Buffer GI comparison)

            const auto& tbl = impl_->ctx->table();
            tbl.vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, impl_->pipeRef.pipeline);
            tbl.vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, impl_->pipeRef.pipeLayout, 0u, 1u, &ds, 0u, nullptr);
            tbl.vkCmdPushConstants(cmd, impl_->pipeRef.pipeLayout, VK_SHADER_STAGE_COMPUTE_BIT, 0u, sizeof(pc), &pc);
            tbl.vkCmdDispatch(cmd, (impl_->width + 7u) / 8u, (impl_->height + 7u) / 8u, 1u);
        });
        if (!st.ok()) return st;
    }

    return impl_->downloadFloat4Image(queue, pool, impl_->hdrFb, /*divideByAlpha=*/true);
}

Result<std::vector<Vec3>> VkCornellRenderer::runNrcFrame(VkQueue queue,
                                                         VkCommandPool pool,
                                                         const CornellSceneParams& scene,
                                                         VkNrcSession& session,
                                                         uint32_t frameIndex,
                                                         uint32_t spp,
                                                         uint32_t trainPixelStride,
                                                         bool runTraining,
                                                         bool useEma,
                                                         bool forceFirstBounce,
                                                         bool readbackImage,
                                                         uint32_t trainStepsOverride) {
    // When evaluating multiple SPP (e.g. 16 SPP for clean PSNR), accumulate 1 SPP per pass so
    // query buffer size never needs to exceed width * height!
    const uint32_t passes = std::max(spp, 1u);
    for (uint32_t p = 0u; p < passes; ++p) {
        const bool doTrainThisPass = runTraining && (p + 1u == passes);
        auto st = cynnl::vk::submitOneShot(*impl_->ctx, queue, pool, [&](VkCommandBuffer cmd) {
            session.recordBeginFrame(cmd);
            recordPathTraceNrc(cmd, scene, session, frameIndex + p * 997u, 1u,
                               trainPixelStride, doTrainThisPass, forceFirstBounce, /*resetAccum=*/(p == 0u));
            session.recordResolveQueries(cmd, impl_->hdrFb.slice(), impl_->pixelCount, useEma, /*useAtomicAccum=*/false);
            if (doTrainThisPass) {
                session.recordTrain(cmd, trainStepsOverride);
            }
        });
        if (!st.ok()) return st;
    }

    if (!readbackImage) {
        return std::vector<Vec3>{};
    }
    return impl_->downloadFloat4Image(queue, pool, impl_->hdrFb, /*divideByAlpha=*/true);
}

Result<std::vector<Vec3>> VkCornellRenderer::renderRasterGi(VkQueue queue,
                                                            VkCommandPool pool,
                                                            const CornellSceneParams& scene,
                                                            VkNrcSession& session,
                                                            RasterGiResolution resolution,
                                                            bool useEma,
                                                            bool addDirect) {
    auto st = cynnl::vk::submitOneShot(*impl_->ctx, queue, pool, [&](VkCommandBuffer cmd) {
        recordGenerateGBuffer(cmd, scene, 1u);
        session.recordRasterGi(cmd, rasterGiInputs(resolution), impl_->indirectGiOut.slice(), useEma);
    });
    if (!st.ok()) return st;

    auto giRes = impl_->downloadFloat4Image(queue, pool, impl_->indirectGiOut, /*divideByAlpha=*/false);
    if (!giRes.ok() || !addDirect) {
        return giRes;
    }

    auto dirRes = impl_->downloadFloat4Image(queue, pool, impl_->gDirectLighting, /*divideByAlpha=*/false);
    if (!dirRes.ok()) return dirRes.status();

    auto& gi = giRes.value();
    const auto& dir = dirRes.value();
    for (size_t i = 0; i < gi.size(); ++i) {
        gi[i] += dir[i];
    }
    return giRes;
}

uint32_t VkCornellRenderer::width() const noexcept { return impl_->width; }
uint32_t VkCornellRenderer::height() const noexcept { return impl_->height; }
uint32_t VkCornellRenderer::pixelCount() const noexcept { return impl_->pixelCount; }
cynnl::vk::BufferSlice VkCornellRenderer::hdrFramebuffer() const noexcept { return impl_->hdrFb.slice(); }
cynnl::vk::BufferSlice VkCornellRenderer::indirectGiBuffer() const noexcept { return impl_->indirectGiOut.slice(); }

RasterGiInputs VkCornellRenderer::rasterGiInputs(RasterGiResolution res) const noexcept {
    RasterGiInputs in{};
    in.gbufferPosRough = impl_->gPosRough.slice();
    in.gbufferNormalValid = impl_->gNormalValid.slice();
    in.gbufferDiffuseDepth = impl_->gDiffuseDepth.slice();
    in.gbufferSpecular = impl_->gSpecular.slice();
    in.cameraPos = Vec3(0.0f, 0.0f, 2.55f);
    in.width = impl_->width;
    in.height = impl_->height;
    in.resolution = res;
    in.bilateralDepthSigma = 0.05f;
    in.bilateralNormalPower = 32.0f;
    return in;
}

} // namespace cynrc::vk

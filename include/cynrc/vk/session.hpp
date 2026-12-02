// Copyright (c) 2026 CyNRC Contributors
// SPDX-License-Identifier: MIT

#pragma once

#include "cynnl/vk/buffer.hpp"
#include "cynnl/vk/context.hpp"
#include "cynnl/vk/network.hpp"
#include "cynnl/vk/profiler.hpp"
#include "cynrc/core/config.hpp"
#include "cynrc/core/cpu_session.hpp"
#include "cynrc/core/records.hpp"
#include "cynrc/core/types.hpp"

#include <cstdint>
#include <memory>

namespace cynrc::vk {

enum class RasterGiResolution : uint8_t {
    Full    = 1u,
    Half    = 2u,
    Quarter = 4u
};

struct VkNrcCreateInfo {
    NrcConfig config;
    uint32_t maxQueries = 262144u;        // Capacity of NrcQuery buffer (Mode 1 Wavefront PT)
    uint32_t maxTrainRecords = 32768u;    // Max training suffixes per frame (~2% of pixels)
    uint32_t maxTrainVertices = 65536u;   // Max training vertices per frame
    uint32_t maxRasterWidth = 1920u;      // Max G-Buffer width (Mode 3 Raster GI)
    uint32_t maxRasterHeight = 1080u;     // Max G-Buffer height (Mode 3 Raster GI)
    uint32_t maxInferChunkSize = 262144u; // Chunk size for VkNetwork scratch VRAM budgeting
    cynnl::ExecutionBackend inferBackend = cynnl::ExecutionBackend::Auto;
    cynnl::ExecutionBackend trainBackend = cynnl::ExecutionBackend::Auto;
};

struct RasterGiInputs {
    cynnl::vk::BufferSlice gbufferPosRough;     // float4[W*H] : xyz = worldPos, w = roughness
    cynnl::vk::BufferSlice gbufferNormalValid;  // float4[W*H] : xyz = normal,   w = validMask (>0)
    cynnl::vk::BufferSlice gbufferDiffuseDepth; // float4[W*H] : xyz = kd,       w = linearDepth
    cynnl::vk::BufferSlice gbufferSpecular;     // float4[W*H] : xyz = ks,       w = unused
    Vec3 cameraPos{0.0f, 0.0f, 0.0f};
    uint32_t width = 0u;
    uint32_t height = 0u;
    RasterGiResolution resolution = RasterGiResolution::Full;
    float bilateralDepthSigma = 0.05f;
    float bilateralNormalPower = 32.0f;
};

// GPU weight descriptor buffers ready to bind in custom Mode 2 Inline Slang shaders (`import cynrc;`)
struct InlineWeightBuffers {
    cynnl::vk::BufferSlice slices;
    cynnl::vk::BufferSlice gridLevels;
    cynnl::vk::BufferSlice encParams;
    cynnl::vk::BufferSlice layers;
    cynnl::vk::BufferSlice fp16Params;
    cynnl::vk::BufferSlice coopLayers;
    cynnl::vk::BufferSlice coopWeights;
    cynnl::vk::BufferSlice coopBiases;

    uint32_t sliceCount = 0u;
    uint32_t paddedEncDim = 0u;
    uint32_t numLayers = 0u;
    uint32_t hiddenWidth = 0u;
    bool useCoopVecOptimalLayout = false;
    bool valid = false;
};

// Non-owning Vulkan 1.3 Neural Radiance Cache session built on cynnl::vk::VkNetwork.
class VkNrcSession {
public:
    VkNrcSession();
    ~VkNrcSession();

    VkNrcSession(const VkNrcSession&) = delete;
    VkNrcSession& operator=(const VkNrcSession&) = delete;
    VkNrcSession(VkNrcSession&&) noexcept;
    VkNrcSession& operator=(VkNrcSession&&) noexcept;

    static Result<VkNrcSession> create(const cynnl::vk::VkContext& ctx, const VkNrcCreateInfo& info);

    // -----------------------------------------------------------------------
    // 1. Frame Lifecycle & Engine-Accessible Buffers
    // -----------------------------------------------------------------------
    // Resets GPU atomic counters (queryCount, trainRecordCount, trainVertexCount) to 0.
    void recordBeginFrame(VkCommandBuffer cmd);

    // Buffers populated by the host engine's Path Tracer / RayGen using cynrc.slang helpers
    [[nodiscard]] cynnl::vk::BufferSlice queryBuffer() const noexcept;
    [[nodiscard]] cynnl::vk::BufferSlice queryCountBuffer() const noexcept;
    [[nodiscard]] cynnl::vk::BufferSlice trainRecordBuffer() const noexcept;
    [[nodiscard]] cynnl::vk::BufferSlice trainRecordCountBuffer() const noexcept;
    [[nodiscard]] cynnl::vk::BufferSlice trainVertexBuffer() const noexcept;
    [[nodiscard]] cynnl::vk::BufferSlice trainVertexCountBuffer() const noexcept;

    // Intermediate resolved training buffers (inspectable for CPU/GPU parity verification)
    [[nodiscard]] cynnl::vk::BufferSlice resolvedTrainInputsBuffer() const noexcept;
    [[nodiscard]] cynnl::vk::BufferSlice resolvedTrainTargetsBuffer() const noexcept;
    [[nodiscard]] cynnl::vk::BufferSlice resolvedTrainCountBuffer() const noexcept;

    // -----------------------------------------------------------------------
    // 2. Mode 1 — Wavefront Path Tracing (Batched Indirect)
    //    PrepareQueries -> CyNNL recordInferIndirect(EMA) -> CompositeQueries
    //    Writes 4 timestamps at [tsBase .. tsBase+3] if profiler != nullptr.
    // -----------------------------------------------------------------------
    void recordResolveQueries(VkCommandBuffer cmd,
                              cynnl::vk::BufferSlice hdrFramebuffer, // float4[maxPixels]
                              uint32_t maxPixels,
                              bool useEma = true,
                              bool useAtomicAccum = true,
                              cynnl::vk::VkTimestampProfiler* profiler = nullptr,
                              uint32_t tsBaseIdx = 0u);

    // -----------------------------------------------------------------------
    // 3. Online Self-Training (Multi-Bounce Bootstrapping + Multi-Step Adam/EMA)
    //    PrepareBootstrap -> CyNNL InferIndirect(EMA) -> ResolveTrainingTargets
    //    -> [PrepareTrainBatch -> CyNNL recordTrainStepIndirect] x steps
    //    Writes 4 timestamps at [tsBase .. tsBase+3] if profiler != nullptr.
    // -----------------------------------------------------------------------
    void recordResolveTrainingOnly(VkCommandBuffer cmd,
                                   bool allowBootstrap,
                                   cynnl::vk::VkTimestampProfiler* profiler = nullptr,
                                   uint32_t tsBaseIdx = 0u);

    void recordTrain(VkCommandBuffer cmd,
                     uint32_t stepsOverride = 0u,
                     cynnl::vk::VkTimestampProfiler* profiler = nullptr,
                     uint32_t tsBaseIdx = 0u);

    // -----------------------------------------------------------------------
    // 4. Mode 2 — Inline Slang (`import cynrc;` / `import cynrc_coopvec;`)
    // -----------------------------------------------------------------------
    Status syncInlineWeights(VkQueue queue, VkCommandPool pool, bool useEma = true);
    [[nodiscard]] InlineWeightBuffers inlineWeights() const noexcept;

    // Dispatches built-in Mode 2 inline evaluation shader (FP16 or CoopVec) on NrcQuery[] -> float4[]
    void recordInlineEval(VkCommandBuffer cmd,
                          cynnl::vk::BufferSlice samplesBuf, // NrcQuery[sampleCount]
                          cynnl::vk::BufferSlice outRadBuf,  // float4[sampleCount]
                          uint32_t sampleCount,
                          bool preferCoopVec = false);

    // -----------------------------------------------------------------------
    // 5. Mode 3 — Raster GI (G-Buffer Full / Half / Quarter + Edge-Aware Bilateral Upsample)
    //    Writes 4 timestamps at [tsBase .. tsBase+3] if profiler != nullptr.
    // -----------------------------------------------------------------------
    void recordRasterGi(VkCommandBuffer cmd,
                        const RasterGiInputs& gbuf,
                        cynnl::vk::BufferSlice indirectGiOut, // float4[W*H]
                        bool useEma = true,
                        cynnl::vk::VkTimestampProfiler* profiler = nullptr,
                        uint32_t tsBaseIdx = 0u);

    // -----------------------------------------------------------------------
    // 6. Synchronization, Dynamic Space Update & Cache Reset
    // -----------------------------------------------------------------------
    Status uploadFromCpu(VkQueue queue, VkCommandPool pool, const CpuNrcSession& cpu);
    Status downloadToCpu(VkQueue queue, VkCommandPool pool, CpuNrcSession& cpu) const;
    Status resetCache(VkQueue queue, VkCommandPool pool, uint64_t newSeed = 0ull);
    Result<float> readLastLoss(VkQueue queue, VkCommandPool pool) const;

    void setSpaceParams(const NrcSpaceParams& params) noexcept;

    // Inspection
    [[nodiscard]] const cynnl::vk::VkNetwork& network() const noexcept;
    [[nodiscard]] const NrcConfig& config() const noexcept;
    [[nodiscard]] const NrcSpaceParams& spaceParams() const noexcept;
    [[nodiscard]] uint64_t frameIndex() const noexcept;
    [[nodiscard]] uint64_t totalTrainSteps() const noexcept;
    [[nodiscard]] bool supportsInlineCoopVec() const noexcept;

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

} // namespace cynrc::vk

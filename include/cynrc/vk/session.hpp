// Copyright (c) 2026 CyNRC Contributors
// SPDX-License-Identifier: MIT

#pragma once

#include "cynnl/vk/buffer.hpp"
#include "cynnl/vk/context.hpp"
#include "cynnl/vk/inline_eval.hpp"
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
    cynnl::ExecutionBackend inferBackend = cynnl::ExecutionBackend::Auto;
    cynnl::ExecutionBackend trainBackend = cynnl::ExecutionBackend::Auto;

    // Frames the host keeps in flight. 0 = no explicit frames (descriptor sets recycled implicitly).
    // With N > 0, call beginFrame(slot) once per frame, after the frame that last used `slot` has
    // completed. Only matters without VK_KHR_push_descriptor.
    uint32_t maxFramesInFlight = 0u;
    // Pipeline cache for the session's kernels and its CyNNL network (VK_NULL_HANDLE = the
    // ExternalVkContext::pipelineCache of the context).
    VkPipelineCache pipelineCache = VK_NULL_HANDLE;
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

// Buffers to bind in custom Mode 2 inline Slang shaders (`import cynrc;` / `import cynrc_coopvec;`).
// They are the live CyNNL buffers (zero copy, CyNNL inline contract): every recordTrain leaves them
// up to date, nothing has to be synchronized. Before reading them in the same queue after training,
// record a COMPUTE_SHADER / SHADER_STORAGE_WRITE -> <your stage> / SHADER_STORAGE_READ barrier.
struct InlineWeightBuffers {
    cynnl::vk::BufferSlice desc;             // one CynnlInlineEvalDesc (StructuredBuffer or ConstantBuffer)
    cynnl::vk::InlineInferBindings network;  // network buffers, indexed by cynnl::vk::InlineBinding;
                                             // network.forPath(InlinePath::Fp16 / CoopVec) gives the
                                             // evaluator order of cynrcEvalInlineFp16 / CoopVec
    bool useEma = true;
    bool coopVecLive = false;                // CoopVec buffers follow training (cynrcEvalInlineCoopVec usable)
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
    // With VkNrcCreateInfo::maxFramesInFlight > 0: call once per frame, after the frame that last
    // used `frameSlot` has completed (forwards to the CyNNL network, gather kernel and descriptor arena).
    void beginFrame(uint32_t frameSlot) noexcept;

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

    // Every record* below returns a Status: when it fails (invalid buffer slice, CyNNL refusal),
    // the command buffer may hold part of the frame and must not be submitted.

    // -----------------------------------------------------------------------
    // 2. Mode 1 — Wavefront Path Tracing (Batched Indirect)
    //    PrepareQueries -> CyNNL recordInferIndirect(EMA) -> CompositeQueries
    //    Writes 4 timestamps at [tsBase .. tsBase+3] if profiler != nullptr.
    // -----------------------------------------------------------------------
    Status recordResolveQueries(VkCommandBuffer cmd,
                                cynnl::vk::BufferSlice hdrFramebuffer, // float4[maxPixels]
                                uint32_t maxPixels,
                                bool useEma = true,
                                bool useAtomicAccum = true,
                                cynnl::vk::VkTimestampProfiler* profiler = nullptr,
                                uint32_t tsBaseIdx = 0u);

    // -----------------------------------------------------------------------
    // 3. Online Self-Training (Multi-Bounce Bootstrapping + Multi-Step Adam/EMA)
    //    PrepareBootstrap -> CyNNL InferIndirect(EMA) -> ResolveTrainingTargets
    //    -> [CyNNL GatherKernel -> CyNNL recordTrainStepIndirect] x steps
    //    Writes 4 timestamps at [tsBase .. tsBase+3] if profiler != nullptr.
    //    recordTrain bootstraps once the cache has applied config().bootstrapMinTrainSteps optimizer
    //    steps (decided on the GPU from the CyNNL train state); recordResolveTrainingOnly bootstraps
    //    whenever allowBootstrap is true.
    // -----------------------------------------------------------------------
    Status recordResolveTrainingOnly(VkCommandBuffer cmd,
                                     bool allowBootstrap,
                                     cynnl::vk::VkTimestampProfiler* profiler = nullptr,
                                     uint32_t tsBaseIdx = 0u);

    Status recordTrain(VkCommandBuffer cmd,
                       uint32_t stepsOverride = 0u,
                       cynnl::vk::VkTimestampProfiler* profiler = nullptr,
                       uint32_t tsBaseIdx = 0u);

    // -----------------------------------------------------------------------
    // 4. Mode 2 — Inline Slang (`import cynrc;` / `import cynrc_coopvec;`)
    // -----------------------------------------------------------------------
    [[nodiscard]] InlineWeightBuffers inlineWeights(bool useEma = true) const noexcept;

    // Dispatches the built-in Mode 2 inline evaluation shader (FP16, or CoopVec when preferCoopVec
    // and supportsInlineCoopVec()) on NrcQuery[] -> float4[]. Starts with a compute -> compute barrier.
    Status recordInlineEval(VkCommandBuffer cmd,
                            cynnl::vk::BufferSlice samplesBuf, // NrcQuery[sampleCount]
                            cynnl::vk::BufferSlice outRadBuf,  // float4[sampleCount]
                            uint32_t sampleCount,
                            bool preferCoopVec = false,
                            bool useEma = true);

    // -----------------------------------------------------------------------
    // 5. Mode 3 — Raster GI (G-Buffer Full / Half / Quarter + Edge-Aware Bilateral Upsample)
    //    Writes 4 timestamps at [tsBase .. tsBase+3] if profiler != nullptr.
    // -----------------------------------------------------------------------
    Status recordRasterGi(VkCommandBuffer cmd,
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
    // Re-initializes the cache network on the GPU exactly like a fresh session (CyNNL reinitialize).
    Status resetCache(VkQueue queue, VkCommandPool pool, uint64_t newSeed = 0ull);
    // Synchronous readbacks (submit + wait): avoid them inside the frame loop.
    Result<float> readLastLoss(VkQueue queue, VkCommandPool pool) const;
    // Optimizer steps applied by the cache (GPU counter: empty or non-finite steps are not counted).
    Result<uint64_t> readTotalTrainSteps(VkQueue queue, VkCommandPool pool) const;
    Result<cynnl::vk::VkNetwork::TrainState> readTrainState(VkQueue queue, VkCommandPool pool) const;
    // Non-blocking: copies the last loss (4 bytes, float) into `dst` (barriers included).
    Status recordLossReadback(VkCommandBuffer cmd, cynnl::vk::BufferSlice dst) const;

    void setSpaceParams(const NrcSpaceParams& params) noexcept;

    // Inspection
    [[nodiscard]] const cynnl::vk::VkNetwork& network() const noexcept;
    [[nodiscard]] const NrcConfig& config() const noexcept;
    [[nodiscard]] const NrcSpaceParams& spaceParams() const noexcept;
    [[nodiscard]] uint64_t frameIndex() const noexcept;
    // True when recordInlineEval(preferCoopVec) / cynrcEvalInlineCoopVec can run: VK_NV_cooperative_vector,
    // a configuration the CoopVec evaluator accepts, and CoopVec buffers that follow training.
    [[nodiscard]] bool supportsInlineCoopVec() const noexcept;

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

} // namespace cynrc::vk

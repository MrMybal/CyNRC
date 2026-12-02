// Copyright (c) 2026 CyNRC Contributors
// SPDX-License-Identifier: MIT

#include "cynrc/core/cpu_session.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstring>

namespace cynrc {

namespace {

inline uint32_t wangHash(uint32_t x) noexcept {
    x = (x ^ 61u) ^ (x >> 16u);
    x *= 9u;
    x = x ^ (x >> 4u);
    x *= 0x27d4eb2du;
    x = x ^ (x >> 15u);
    return x;
}

inline bool hasNonZeroReflectance(Vec3 kd, Vec3 ks) noexcept {
    const Vec3 r = computeReflectanceFactor(kd, ks);
    return std::max({r.x, r.y, r.z}) >= 1e-4f;
}

// Scale down the final linear output layer weights so initial predicted radiance starts near 0
// even for unit-magnitude analytic encodings (e.g., TriangleWave), preventing initial bootstrap blowup.
void dampInitialOutputLayer(cynnl::CpuNetwork& net) noexcept {
    const auto& layers = net.mlp().layers();
    if (layers.empty()) {
        return;
    }
    const auto& outLay = layers.back();
    const uint32_t wBegin = outLay.weightOffset;
    const uint32_t wEnd = wBegin + outLay.outDim * outLay.inDim;
    auto& master = net.mlpMasterParams();
    auto& ema = net.mlpEmaParams();
    constexpr float kOutInitScale = 0.05f;
    for (uint32_t i = wBegin; i < wEnd && i < master.size(); ++i) {
        master[i] *= kOutInitScale;
        ema[i] = master[i];
    }
    net.syncDerivedWeights();
}

} // namespace

Result<CpuNrcSession> CpuNrcSession::create(const NrcConfig& cfg) {
    if (auto st = validateNrcConfig(cfg); !st.ok()) {
        return st;
    }

    auto netRes = cynnl::CpuNetwork::create(buildCynnlNetworkConfig(cfg));
    if (!netRes.ok()) {
        return netRes.status();
    }

    CpuNrcSession session;
    session.cfg_ = cfg;
    session.space_ = cfg.toSpaceParams();
    session.network_ = std::move(netRes.value());
    dampInitialOutputLayer(session.network_);
    return session;
}

void CpuNrcSession::setSpaceParams(const NrcSpaceParams& params) noexcept {
    space_ = params;
}

Status CpuNrcSession::resetCache(uint64_t newSeed) {
    if (newSeed != 0ull) {
        cfg_.seed = newSeed;
    }
    auto netRes = cynnl::CpuNetwork::create(buildCynnlNetworkConfig(cfg_));
    if (!netRes.ok()) {
        return netRes.status();
    }
    network_ = std::move(netRes.value());
    dampInitialOutputLayer(network_);
    frameIndex_ = 0ull;
    totalTrainSteps_ = 0ull;
    return Status::success();
}

Vec3 CpuNrcSession::querySurface(const NrcSurfaceSample& sample,
                                 bool useEma,
                                 cynnl::CpuPrecisionMode precision) const {
    std::array<float, kNrcInputDim> inArr{};
    packNrcInput(sample, space_, inArr);

    std::array<float, kNrcOutputDim> outArr{};
    network_.infer(inArr, outArr, 1u, useEma, precision, 0u);

    const Vec3 pred = sanitizeAndClampRadiance(Vec3(outArr.data()), space_.maxTrainRadiance);
    return remodulateRadiance(pred, sample.diffuseAlbedo, sample.specularAlbedo,
                              (space_.radiometryFlags & kNrcSpaceFlagFactorize) != 0u);
}

void CpuNrcSession::querySurfaces(std::span<const NrcSurfaceSample> samples,
                                  std::span<Vec3> outRadiance,
                                  bool remodulate,
                                  bool useEma,
                                  cynnl::CpuPrecisionMode precision) const {
    const uint32_t count = static_cast<uint32_t>(std::min(samples.size(), outRadiance.size()));
    if (count == 0u) {
        return;
    }

    std::vector<float> packedIn(static_cast<size_t>(count) * kNrcInputDim);
    std::vector<float> rawOut(static_cast<size_t>(count) * kNrcOutputDim);

    cynnl::parallelFor(count, [&](uint32_t begin, uint32_t end, uint32_t) {
        for (uint32_t i = begin; i < end; ++i) {
            std::span<float, kNrcInputDim> dst(packedIn.data() + static_cast<size_t>(i) * kNrcInputDim, kNrcInputDim);
            packNrcInput(samples[i], space_, dst);
        }
    });

    network_.infer(packedIn, rawOut, count, useEma, precision, 0u);

    const bool doRemod = remodulate && ((space_.radiometryFlags & kNrcSpaceFlagFactorize) != 0u);
    cynnl::parallelFor(count, [&](uint32_t begin, uint32_t end, uint32_t) {
        for (uint32_t i = begin; i < end; ++i) {
            const Vec3 pred = sanitizeAndClampRadiance(
                Vec3(rawOut.data() + static_cast<size_t>(i) * kNrcOutputDim),
                space_.maxTrainRadiance);
            outRadiance[i] = remodulateRadiance(pred, samples[i].diffuseAlbedo, samples[i].specularAlbedo, doRemod);
        }
    });
}

void CpuNrcSession::resolveQueries(std::span<const NrcQuery> queries,
                                   std::span<Vec3> hdrFramebuffer,
                                   bool useEma,
                                   cynnl::CpuPrecisionMode precision) const {
    const uint32_t count = static_cast<uint32_t>(queries.size());
    if (count == 0u) {
        return;
    }

    std::vector<float> packedIn(static_cast<size_t>(count) * kNrcInputDim);
    std::vector<float> rawOut(static_cast<size_t>(count) * kNrcOutputDim);

    cynnl::parallelFor(count, [&](uint32_t begin, uint32_t end, uint32_t) {
        for (uint32_t i = begin; i < end; ++i) {
            std::span<float, kNrcInputDim> dst(packedIn.data() + static_cast<size_t>(i) * kNrcInputDim, kNrcInputDim);
            if ((queries[i].flags & kNrcQueryFlagValid) != 0u) {
                packQueryInput(queries[i], space_, dst);
            } else {
                std::fill(dst.begin(), dst.end(), 0.0f);
            }
        }
    });

    network_.infer(packedIn, rawOut, count, useEma, precision, 0u);

    const bool globalFactorize = (space_.radiometryFlags & kNrcSpaceFlagFactorize) != 0u;
    for (uint32_t i = 0u; i < count; ++i) {
        const auto& q = queries[i];
        if ((q.flags & kNrcQueryFlagValid) == 0u || q.pixelIndex >= hdrFramebuffer.size()) {
            continue;
        }
        const Vec3 pred = sanitizeAndClampRadiance(
            Vec3(rawOut.data() + static_cast<size_t>(i) * kNrcOutputDim),
            space_.maxTrainRadiance);
        const bool factorize = globalFactorize && ((q.flags & kNrcQueryFlagSkipDemod) == 0u);
        const Vec3 scattered = remodulateRadiance(pred, Vec3(q.diffuseAlbedo), Vec3(q.specularAlbedo), factorize);
        const Vec3 contrib = Vec3(q.throughput) * scattered;
        if (isFinite(contrib)) {
            hdrFramebuffer[q.pixelIndex] += contrib;
        }
    }
}

ResolvedTrainingData CpuNrcSession::resolveTrainingTargets(std::span<const NrcTrainRecord> records,
                                                           std::span<const NrcTrainVertex> vertices,
                                                           bool allowBootstrap) const {
    ResolvedTrainingData out;
    if (records.empty() || vertices.empty()) {
        return out;
    }

    const uint32_t recCount = static_cast<uint32_t>(records.size());
    const uint32_t vtxCount = static_cast<uint32_t>(vertices.size());

    // Pass A: Collect terminal vertices that require EMA cache bootstrapping
    std::vector<uint32_t> recToBootIdx(recCount, kInvalidIndex);
    std::vector<uint32_t> bootVertexIndices;
    bootVertexIndices.reserve(recCount);

    if (allowBootstrap) {
        for (uint32_t r = 0u; r < recCount; ++r) {
            const auto& rec = records[r];
            if ((rec.flags & kNrcRecordFlagHasBootstrap) != 0u && rec.terminalVertex < vtxCount) {
                const auto& tv = vertices[rec.terminalVertex];
                if ((tv.flags & kNrcVertexFlagValid) != 0u) {
                    recToBootIdx[r] = static_cast<uint32_t>(bootVertexIndices.size());
                    bootVertexIndices.push_back(rec.terminalVertex);
                }
            }
        }
    }

    // Pass B: Evaluate EMA cache on terminal vertices (infinite-bounce bootstrapping)
    const uint32_t bootCount = static_cast<uint32_t>(bootVertexIndices.size());
    std::vector<float> bootPred(static_cast<size_t>(bootCount) * kNrcOutputDim, 0.0f);
    if (bootCount > 0u) {
        std::vector<float> bootIn(static_cast<size_t>(bootCount) * kNrcInputDim);
        cynnl::parallelFor(bootCount, [&](uint32_t begin, uint32_t end, uint32_t) {
            for (uint32_t b = begin; b < end; ++b) {
                std::span<float, kNrcInputDim> dst(
                    bootIn.data() + static_cast<size_t>(b) * kNrcInputDim, kNrcInputDim);
                packTrainVertexInput(vertices[bootVertexIndices[b]], space_, dst);
            }
        });
        network_.infer(bootIn, bootPred, bootCount, /*useEmaWeights=*/true, cynnl::CpuPrecisionMode::Fp32, 0u);
    }

    // Pass C: Walk each suffix chain backward v_{k-1} -> v_0, demodulate & clamp HDR
    out.inputs.reserve(static_cast<size_t>(vtxCount) * kNrcInputDim);
    out.targets.reserve(static_cast<size_t>(vtxCount) * kNrcOutputDim);
    out.bootstrapCount = bootCount;

    const bool globalFactorize = (space_.radiometryFlags & kNrcSpaceFlagFactorize) != 0u;
    const bool indirectOnly = (space_.radiometryFlags & kNrcSpaceFlagIndirectOnly) != 0u;

    for (uint32_t r = 0u; r < recCount; ++r) {
        const auto& rec = records[r];
        if (rec.vertexCount == 0u || rec.vertexOffset >= vtxCount) {
            continue;
        }
        const uint32_t chainLen = std::min(rec.vertexCount, vtxCount - rec.vertexOffset);

        // Initialize L_next from terminal vertex cache bootstrap (remodulated to scattered radiance)
        Vec3 accumRadiance{0.0f, 0.0f, 0.0f};
        if (recToBootIdx[r] != kInvalidIndex) {
            const uint32_t bIdx = recToBootIdx[r];
            const auto& tv = vertices[rec.terminalVertex];
            const Vec3 rawBoot = sanitizeAndClampRadiance(
                Vec3(bootPred.data() + static_cast<size_t>(bIdx) * kNrcOutputDim),
                space_.maxTrainRadiance);
            const bool factorizeTerm = globalFactorize && ((tv.flags & kNrcVertexFlagSkipDemod) == 0u);
            accumRadiance = remodulateRadiance(rawBoot, Vec3(tv.diffuseAlbedo), Vec3(tv.specularAlbedo), factorizeTerm);
            if (indirectOnly) {
                Vec3 termDirect = Vec3(tv.directRadiance);
                if (isFinite(termDirect)) {
                    accumRadiance = sanitizeAndClampRadiance(accumRadiance + termDirect, space_.maxTrainRadiance * 4.0f);
                }
            }
        }

        // Backward recurrence: L_total(v_i) = L_direct(v_i) + w_i * L_total(v_{i+1})
        for (int i = static_cast<int>(chainLen) - 1; i >= 0; --i) {
            const auto& v = vertices[rec.vertexOffset + static_cast<uint32_t>(i)];

            Vec3 direct = Vec3(v.directRadiance);
            if (!isFinite(direct)) {
                direct = Vec3(0.0f);
            }
            Vec3 w = Vec3(v.bounceThroughput);
            if (!isFinite(w)) {
                w = Vec3(0.0f);
            }

            const Vec3 indirect = sanitizeAndClampRadiance(w * accumRadiance, space_.maxTrainRadiance * 4.0f);
            const Vec3 totalScattered = sanitizeAndClampRadiance(direct + indirect, space_.maxTrainRadiance * 4.0f);
            accumRadiance = totalScattered;

            if ((v.flags & kNrcVertexFlagValid) == 0u) {
                continue;
            }

            const Vec3 kd(v.diffuseAlbedo);
            const Vec3 ks(v.specularAlbedo);
            const bool factorize = globalFactorize && ((v.flags & kNrcVertexFlagSkipDemod) == 0u);
            if (factorize && !hasNonZeroReflectance(kd, ks)) {
                continue;
            }

            const Vec3 targetScattered = indirectOnly ? indirect : totalScattered;
            const Vec3 demodTarget = demodulateRadiance(targetScattered, kd, ks, space_.demodEpsilon, factorize);
            const Vec3 cleanTarget = sanitizeAndClampRadiance(demodTarget, space_.maxTrainRadiance);

            const size_t inBase = out.inputs.size();
            out.inputs.resize(inBase + kNrcInputDim);
            std::span<float, kNrcInputDim> dstIn(out.inputs.data() + inBase, kNrcInputDim);
            packTrainVertexInput(v, space_, dstIn);

            out.targets.push_back(cleanTarget.x);
            out.targets.push_back(cleanTarget.y);
            out.targets.push_back(cleanTarget.z);
            ++out.sampleCount;
        }
    }

    return out;
}

NrcTrainStats CpuNrcSession::resolveAndTrain(std::span<const NrcTrainRecord> records,
                                             std::span<const NrcTrainVertex> vertices,
                                             uint32_t stepsOverride) {
    NrcTrainStats stats{};
    const bool allowBootstrap = (totalTrainSteps_ >= cfg_.bootstrapMinTrainSteps);
    const ResolvedTrainingData resolved = resolveTrainingTargets(records, vertices, allowBootstrap);
    stats.resolvedSamples = resolved.sampleCount;
    stats.bootstrapQueries = resolved.bootstrapCount;

    const uint32_t steps = (stepsOverride > 0u) ? stepsOverride : cfg_.trainStepsPerFrame;
    if (resolved.sampleCount == 0u || steps == 0u) {
        ++frameIndex_;
        stats.totalTrainSteps = totalTrainSteps_;
        return stats;
    }

    const uint32_t batchCount = std::min(resolved.sampleCount, cfg_.trainBatchSize);

    if (steps == 1u && resolved.sampleCount <= cfg_.trainBatchSize) {
        stats.lastLoss = network_.trainStep(resolved.inputs, resolved.targets, resolved.sampleCount, 0u);
        stats.stepsExecuted = 1u;
        ++totalTrainSteps_;
    } else {
        std::vector<float> batchIn(static_cast<size_t>(batchCount) * kNrcInputDim);
        std::vector<float> batchTgt(static_cast<size_t>(batchCount) * kNrcOutputDim);

        for (uint32_t s = 0u; s < steps; ++s) {
            const uint32_t stepSeed = wangHash(static_cast<uint32_t>(frameIndex_ * 7919ull + s * 104729ull + 13u));
            for (uint32_t i = 0u; i < batchCount; ++i) {
                const uint32_t srcIdx = wangHash(i ^ stepSeed) % resolved.sampleCount;
                std::memcpy(batchIn.data() + static_cast<size_t>(i) * kNrcInputDim,
                            resolved.inputs.data() + static_cast<size_t>(srcIdx) * kNrcInputDim,
                            kNrcInputDim * sizeof(float));
                std::memcpy(batchTgt.data() + static_cast<size_t>(i) * kNrcOutputDim,
                            resolved.targets.data() + static_cast<size_t>(srcIdx) * kNrcOutputDim,
                            kNrcOutputDim * sizeof(float));
            }
            stats.lastLoss = network_.trainStep(batchIn, batchTgt, batchCount, 0u);
            ++stats.stepsExecuted;
            ++totalTrainSteps_;
        }
    }

    ++frameIndex_;
    stats.totalTrainSteps = totalTrainSteps_;
    return stats;
}

} // namespace cynrc

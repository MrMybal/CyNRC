// Copyright (c) 2026 CyNRC Contributors
// SPDX-License-Identifier: MIT
//
// A synthetic scene with one lit zone, shared by the CPU and Vulkan tests of the reaction to a scene change
// (A1). The radiance field is smooth in the box [-1, 1]^3; inside the zone (about 10 % of the volume) it is
// multiplied by `light`, so light = 1 -> 0.02 switches off the lamp of that zone.

#pragma once

#include "cynrc/core/cpu_session.hpp"

#include <cmath>
#include <cstdint>
#include <vector>

namespace cynrc::test {

struct LitZoneScene {
    Vec3 zoneMin{0.0f, 0.0f, 0.0f};
    Vec3 zoneMax{0.92f, 0.92f, 0.92f};

    [[nodiscard]] bool inZone(const Vec3& p) const {
        return p.x >= zoneMin.x && p.x <= zoneMax.x && p.y >= zoneMin.y && p.y <= zoneMax.y && p.z >= zoneMin.z &&
               p.z <= zoneMax.z;
    }
    [[nodiscard]] Vec3 radiance(const Vec3& p, float light) const {
        const Vec3 v(0.5f + 0.25f * std::sin(5.0f * p.x), 0.4f + 0.2f * std::sin(4.0f * p.y + 1.0f),
                     0.4f + 0.2f * std::cos(6.0f * p.z));
        return inZone(p) ? v * light : v;
    }
    [[nodiscard]] static NrcConfig config() {
        NrcConfig cfg = NrcConfig::makePreset(NrcPreset::Balanced, {-1.0f, -1.0f, -1.0f}, {1.0f, 1.0f, 1.0f});
        cfg.trainBatchSize = 2048u;
        return cfg;
    }

    // One frame of training data: `count` single-vertex suffixes, uniform in the box.
    void frame(Rng& rng, uint32_t count, float light, std::vector<NrcTrainRecord>& records,
               std::vector<NrcTrainVertex>& vertices) const {
        records.assign(count, NrcTrainRecord{});
        vertices.assign(count, NrcTrainVertex{});
        for (uint32_t i = 0u; i < count; ++i) {
            const float x = rng.nextUniform(-1.0f, 1.0f);
            const float y = rng.nextUniform(-1.0f, 1.0f);
            const float z = rng.nextUniform(-1.0f, 1.0f);
            const Vec3 p(x, y, z);
            NrcTrainVertex& v = vertices[i];
            p.storeTo(v.position);
            Vec3(0.0f, 0.0f, 1.0f).storeTo(v.viewDir);
            Vec3(0.7f).storeTo(v.diffuseAlbedo);
            radiance(p, light).storeTo(v.directRadiance);
            records[i] = NrcTrainRecord{i, 1u, kInvalidIndex, 0u};
        }
    }

    // Test points inside or outside the zone.
    [[nodiscard]] std::vector<NrcSurfaceSample> probes(uint32_t count, bool inside) const {
        Rng rng(77ull);
        std::vector<NrcSurfaceSample> out;
        while (out.size() < count) {
            const float x = rng.nextUniform(-1.0f, 1.0f);
            const float y = rng.nextUniform(-1.0f, 1.0f);
            const float z = rng.nextUniform(-1.0f, 1.0f);
            NrcSurfaceSample s{};
            s.position = Vec3(x, y, z);
            s.viewDir = Vec3(0.0f, 0.0f, 1.0f);
            s.diffuseAlbedo = Vec3(0.7f);
            if (inZone(s.position) == inside) {
                out.push_back(s);
            }
        }
        return out;
    }

    // Mean absolute error of the cache on `probes`, relative to the mean radiance with the light on.
    [[nodiscard]] double error(const std::vector<NrcSurfaceSample>& probes, const std::vector<Vec3>& cache,
                               float light) const {
        double err = 0.0;
        double ref = 0.0;
        for (size_t i = 0u; i < probes.size(); ++i) {
            err += std::fabs(luminance(cache[i]) - luminance(radiance(probes[i].position, light)));
            ref += luminance(radiance(probes[i].position, 1.0f));
        }
        return err / ref;
    }
    [[nodiscard]] double error(const CpuNrcSession& session, const std::vector<NrcSurfaceSample>& probes,
                               float light) const {
        std::vector<Vec3> out(probes.size());
        session.querySurfaces(probes, out, /*remodulate=*/true, /*useEma=*/true);
        return error(probes, out, light);
    }
};

} // namespace cynrc::test

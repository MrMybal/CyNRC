// Copyright (c) 2026 CyNRC Contributors
// SPDX-License-Identifier: MIT
//
// Invalid NrcSpaceParams, shared by the CPU and Vulkan tests of setSpaceParams (B4).

#pragma once

#include "cynrc/core/records.hpp"

#include <limits>
#include <string>

namespace cynrc::test {

// Calls fn(name, params) with copies of `good` that each break one rule.
template <typename Fn>
void forEachBadSpaceParams(const NrcSpaceParams& good, Fn&& fn) {
    constexpr float nan = std::numeric_limits<float>::quiet_NaN();
    constexpr float inf = std::numeric_limits<float>::infinity();
    constexpr float big = std::numeric_limits<float>::max();
    const auto with = [&](const char* name, auto&& change) {
        NrcSpaceParams p = good;
        change(p);
        fn(std::string(name), p);
    };
    with("NaN box", [&](NrcSpaceParams& p) { p.aabbMin[1] = nan; });
    with("infinite box", [&](NrcSpaceParams& p) { p.aabbMax[2] = inf; });
    with("empty box", [&](NrcSpaceParams& p) { p.aabbMax[0] = p.aabbMin[0]; });
    with("inverted box", [&](NrcSpaceParams& p) { p.aabbMax[1] = p.aabbMin[1] - 1.0f; });
    with("box whose size overflows", [&](NrcSpaceParams& p) { p.aabbMin[0] = -big; p.aabbMax[0] = big; });
    with("contractionRadius 0", [&](NrcSpaceParams& p) { p.contractionRadius = 0.0f; });
    with("contractionRadius NaN", [&](NrcSpaceParams& p) { p.contractionRadius = nan; });
    with("demodEpsilon 0", [&](NrcSpaceParams& p) { p.demodEpsilon = 0.0f; });
    with("demodEpsilon inf", [&](NrcSpaceParams& p) { p.demodEpsilon = inf; });
    with("maxTrainRadiance -1", [&](NrcSpaceParams& p) { p.maxTrainRadiance = -1.0f; });
    with("maxTrainRadiance NaN", [&](NrcSpaceParams& p) { p.maxTrainRadiance = nan; });
    with("spreadTerminationC -1", [&](NrcSpaceParams& p) { p.spreadTerminationC = -1.0f; });
    with("spreadTerminationC NaN", [&](NrcSpaceParams& p) { p.spreadTerminationC = nan; });
    with("unknown mapping mode", [&](NrcSpaceParams& p) { p.mappingMode = 3u; });
}

} // namespace cynrc::test

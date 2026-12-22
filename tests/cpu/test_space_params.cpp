// Copyright (c) 2026 CyNRC Contributors
// SPDX-License-Identifier: MIT
//
// B4: the space parameters given to a running session are checked like those of NrcConfig.

#include <doctest/doctest.h>

#include "../bad_space_params.hpp"
#include "cynrc/core/cpu_session.hpp"

#include <cstring>
#include <limits>

using namespace cynrc;

TEST_CASE("B4: a CPU session refuses invalid space parameters and keeps its own") {
    const NrcConfig cfg = NrcConfig::makePreset(NrcPreset::Lite, {-1.0f, -1.0f, -1.0f}, {1.0f, 1.0f, 1.0f});
    auto sess = CpuNrcSession::create(cfg).value();
    const NrcSpaceParams good = sess.spaceParams();

    test::forEachBadSpaceParams(good, [&](const std::string& name, const NrcSpaceParams& bad) {
        INFO(name);
        CHECK(validateSpaceParams(bad).code == StatusCode::InvalidArgument);
        const Status st = sess.setSpaceParams(bad);
        CHECK(st.code == StatusCode::InvalidArgument);
        CHECK_FALSE(st.message.empty());
        CHECK(std::memcmp(&sess.spaceParams(), &good, sizeof(good)) == 0);
    });

    // A moving box (camera-relative host) is accepted.
    NrcSpaceParams moved = good;
    for (int a = 0; a < 3; ++a) {
        moved.aabbMin[a] += 250.0f;
        moved.aabbMax[a] += 250.0f;
    }
    CHECK(sess.setSpaceParams(moved).ok());
    CHECK(std::memcmp(&sess.spaceParams(), &moved, sizeof(moved)) == 0);
}

TEST_CASE("B4: a configuration is refused by the same rules as the parameters of a session") {
    const NrcConfig good = NrcConfig::makePreset(NrcPreset::Lite, {-1.0f, -1.0f, -1.0f}, {1.0f, 1.0f, 1.0f});
    REQUIRE(validateNrcConfig(good).ok());
    REQUIRE(validateSpaceParams(good.toSpaceParams()).ok());

    // max - min overflows: the normalization of every position would give 0.
    NrcConfig huge = good;
    huge.aabbMin.x = -std::numeric_limits<float>::max();
    huge.aabbMax.x = std::numeric_limits<float>::max();
    CHECK(validateNrcConfig(huge).code == StatusCode::InvalidArgument);

    NrcConfig mode = good;
    mode.spaceMapping = static_cast<SpaceMappingMode>(3);
    CHECK(validateNrcConfig(mode).code == StatusCode::InvalidArgument);

    NrcConfig spread = good;
    spread.trainSpreadTerminationC = std::numeric_limits<float>::quiet_NaN();
    CHECK(validateNrcConfig(spread).code == StatusCode::InvalidArgument);
}

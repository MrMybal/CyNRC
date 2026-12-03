// Copyright (c) 2026 CyNRC Contributors
// SPDX-License-Identifier: MIT

#include "vk_test_harness.hpp"

#include <cstdlib>
#include <iostream>

namespace cynrc::vk::test {

VkTestHarness::~VkTestHarness() {
    shutdown();
}

VkTestHarness& VkTestHarness::shared() {
    static VkTestHarness instance;
    static bool attempted = false;
    if (!attempted) {
        attempted = true;
        std::string err;
        if (!instance.init(&err)) {
            instance.initError_ = err;
        }
    }
    return instance;
}

bool VkTestHarness::init(std::string* outError) {
    shutdown();

    cynnl::vk::HeadlessHostOptions opts{};
    opts.readEnvironment = true; // CYNNL_VK_VALIDATION, CYNNL_VK_DEVICE, CYNNL_VK_DISABLE
    if (const char* filter = std::getenv("CYNRC_VK_DEVICE"); filter != nullptr && filter[0] != '\0') {
        opts.deviceNameFilter = filter;
    }

    auto hostRes = cynnl::vk::HeadlessHost::create(opts);
    if (!hostRes.ok()) {
        if (outError) *outError = hostRes.status().message;
        return false;
    }
    host_ = std::move(hostRes.value());

    const auto& caps = host_->ctx().capabilities();
    std::cout << "[CyNRC Vulkan Test] Device: " << caps.deviceName
              << " | subgroup=" << caps.subgroupSize
              << " | FP16=" << (caps.supportsFp16 ? "YES" : "NO")
              << " | DP4a=" << (caps.supportsDp4a ? "YES" : "NO")
              << " | CoopMat=" << (caps.canUseCoopMat16x16x16 ? "16x16x16" : "NO")
              << " | CoopVec=" << (caps.supportsCoopVec ? "YES" : "NO")
              << " | PushDescriptor=" << (caps.supportsPushDescriptor ? "YES" : "NO")
              << " | Validation=" << (host_->validationEnabled() ? "ON" : "OFF")
              << std::endl;

    initialized_ = true;
    return true;
}

void VkTestHarness::shutdown() noexcept {
    host_.reset();
    initialized_ = false;
}

} // namespace cynrc::vk::test

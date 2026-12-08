// Copyright (c) 2026 CyNRC Contributors
// SPDX-License-Identifier: MIT

#include "vk_test_harness.hpp"

#include <cstdlib>
#include <cstring>
#include <iostream>

namespace cynrc::vk::test {

namespace {
bool envTrue(const char* name) {
    const char* v = std::getenv(name);
    return v != nullptr && v[0] != '\0' && std::strcmp(v, "0") != 0;
}
} // namespace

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

    // The engine's way: one ExternalVkContext, one VkContext shared by CyNNL and CyNRC.
    ext_ = host_->externalContext();
    forceCommon_ = envTrue("CYNRC_VK_FORCE_COMMON");
    if (forceCommon_) {
        ext_.disableCooperativeVector = true;
        ext_.disableCooperativeMatrix = true;
    }
    spirvFromDir_ = envTrue("CYNRC_VK_SPIRV_FROM_DIR") || !cynrc::vk::hasEmbeddedSpirv();
    if (spirvFromDir_) {
#if defined(CYNRC_TEST_SPIRV_DIR)
        auto n = spirv_.loadDirectory(CYNRC_TEST_SPIRV_DIR, /*requireAll=*/true);
        if (!n.ok()) {
            if (outError) *outError = n.status().message;
            host_.reset();
            return false;
        }
        ext_.shaderSource = &spirv_;
#else
        if (outError) *outError = "cynrc_vk embeds no SPIR-V and CYNRC_TEST_SPIRV_DIR is not defined";
        host_.reset();
        return false;
#endif
    }
    auto ctxRes = cynnl::vk::VkContext::create(ext_);
    if (!ctxRes.ok()) {
        if (outError) *outError = ctxRes.status().message;
        host_.reset();
        return false;
    }
    ctx_ = std::move(ctxRes.value());

    const auto& caps = ctx_.capabilities();
    std::cout << "[CyNRC Vulkan Test] Device: " << caps.deviceName
              << " | subgroup=" << caps.subgroupSize
              << " | FP16=" << (caps.supportsFp16 ? "YES" : "NO")
              << " | DP4a=" << (caps.supportsDp4a ? "YES" : "NO")
              << " | CoopMat=" << (caps.canUseCoopMat16x16x16 ? "16x16x16" : "NO")
              << " | CoopVec=" << (caps.supportsCoopVec ? "YES" : "NO")
              << " | PushDescriptor=" << (caps.supportsPushDescriptor ? "YES" : "NO")
              << " | Validation=" << (host_->validationEnabled() ? "ON" : "OFF")
              << " | ForcedCommon=" << (forceCommon_ ? "YES" : "NO")
              << " | SPIR-V=" << (spirvFromDir_ ? "directory" : "embedded")
              << std::endl;

    initialized_ = true;
    return true;
}

void VkTestHarness::shutdown() noexcept {
    ctx_ = {};
    ext_ = {};
    host_.reset();
    spirv_.clear();
    initialized_ = false;
}

} // namespace cynrc::vk::test

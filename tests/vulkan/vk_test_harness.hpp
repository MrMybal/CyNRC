// Copyright (c) 2026 CyNRC Contributors
// SPDX-License-Identifier: MIT

#pragma once

#include "cynnl/vk/buffer.hpp"
#include "cynnl/vk/context.hpp"
#include "cynnl/vk/headless_host.hpp"
#include "cynrc/vk/shader_source.hpp"

#include <algorithm>
#include <memory>
#include <string>
#include <vector>

namespace cynrc::vk::test {

// Host-side Vulkan 1.3 fixture built on cynnl::vk::HeadlessHost: it owns VkInstance & VkDevice,
// enables what cynnl::vk::queryDeviceRequirements() reports and hands the enabled feature chain to
// the non-owning cynnl::vk::VkContext. Environment: CYNRC_VK_DEVICE / CYNNL_VK_DEVICE (device name
// filter), CYNNL_VK_VALIDATION=1 (Khronos validation + synchronization validation),
// CYNNL_VK_DISABLE=coopmat,coopvec,dp4a,atomics,push,bda,sgsc (exercise the fallbacks: features left
// off the device), CYNRC_VK_FORCE_COMMON=1 (features on, but the derived context sets
// ExternalVkContext::disableCooperativeVector/Matrix: the common path, as an engine would force it),
// CYNRC_VK_SPIRV_FROM_DIR=1 (CyNRC's programs from the SPIR-V files of the build through
// ExternalVkContext::shaderSource; always the case when cynrc_vk embeds none).
// ctx() is a VkContext derived from the host's ExternalVkContext (VkContext::create), as an engine does.
class VkTestHarness {
public:
    VkTestHarness() = default;
    ~VkTestHarness();

    VkTestHarness(const VkTestHarness&) = delete;
    VkTestHarness& operator=(const VkTestHarness&) = delete;

    static VkTestHarness& shared();

    bool init(std::string* outError = nullptr);
    void shutdown() noexcept;

    [[nodiscard]] bool ok() const noexcept { return initialized_; }
    [[nodiscard]] const cynnl::vk::VkContext& ctx() const noexcept { return ctx_; }
    // The ExternalVkContext ctx() was created from (tests derive their own variants of it).
    [[nodiscard]] const cynnl::vk::ExternalVkContext& externalContext() const noexcept { return ext_; }
    [[nodiscard]] bool forcedCommonPath() const noexcept { return forceCommon_; }
    [[nodiscard]] bool spirvFromDirectory() const noexcept { return spirvFromDir_; }
    [[nodiscard]] VkQueue queue() const noexcept { return host_->queue(); }
    [[nodiscard]] VkCommandPool commandPool() const noexcept { return host_->commandPool(); }
    [[nodiscard]] const std::string& initError() const noexcept { return initError_; }
    // Validation messages reported since start-up (0 when CYNNL_VK_VALIDATION is not set).
    [[nodiscard]] uint32_t validationErrorCount() const noexcept {
        return host_ ? host_->validationErrorCount() : 0u;
    }

    template <typename T>
    cynnl::vk::GpuBuffer makeHostStorageBuffer(const std::vector<T>& data,
                                               VkBufferUsageFlags extraUsage = 0u) const {
        const VkDeviceSize bytes = std::max<VkDeviceSize>(16u, data.size() * sizeof(T));
        auto res = cynnl::vk::GpuBuffer::create(
            ctx(), bytes,
            VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_SRC_BIT |
                VK_BUFFER_USAGE_TRANSFER_DST_BIT | extraUsage,
            VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT);
        if (!res.ok()) {
            return {};
        }
        auto buf = std::move(res.value());
        if (!data.empty()) {
            (void)buf.uploadHost(data.data(), data.size() * sizeof(T));
        }
        return buf;
    }

    cynnl::vk::GpuBuffer makeEmptyHostStorageBuffer(VkDeviceSize bytes) const {
        auto res = cynnl::vk::GpuBuffer::create(
            ctx(), std::max<VkDeviceSize>(16u, bytes),
            VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_SRC_BIT |
                VK_BUFFER_USAGE_TRANSFER_DST_BIT,
            VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT);
        return res.ok() ? std::move(res.value()) : cynnl::vk::GpuBuffer{};
    }

    // Records with `rec` (VkCommandBuffer -> cynnl::Status, the CyNNL 0.3 record* convention), then
    // submits and waits. A recording error is returned first (cynnl::vk::submitOneShot takes a void
    // callback and cannot cancel, so the partial command buffer is still submitted: tests only).
    template <typename F>
    cynnl::Status recordAndSubmit(F&& rec) const {
        cynnl::Status recSt = cynnl::Status::success();
        auto st = cynnl::vk::submitOneShot(ctx(), queue(), commandPool(), [&](VkCommandBuffer cmd) {
            recSt = rec(cmd);
        });
        return recSt.ok() ? st : recSt;
    }

    template <typename T>
    bool copyToDeviceBuffer(cynnl::vk::BufferSlice dst, const std::vector<T>& src) const {
        if (src.empty()) return true;
        auto stg = makeHostStorageBuffer(src);
        if (!stg.valid()) return false;
        const VkDeviceSize bytes = src.size() * sizeof(T);
        auto st = cynnl::vk::submitOneShot(ctx(), queue(), commandPool(), [&](VkCommandBuffer cmd) {
            VkBufferCopy cp{0u, dst.offset, bytes};
            ctx().table().vkCmdCopyBuffer(cmd, stg.handle(), dst.buffer, 1u, &cp);
        });
        return st.ok();
    }

    template <typename T>
    std::vector<T> readFromDeviceBuffer(cynnl::vk::BufferSlice src, size_t count) const {
        std::vector<T> out(count);
        if (count == 0u) return out;
        const VkDeviceSize bytes = count * sizeof(T);
        auto stg = makeEmptyHostStorageBuffer(bytes);
        if (!stg.valid()) return {};
        auto st = cynnl::vk::submitOneShot(ctx(), queue(), commandPool(), [&](VkCommandBuffer cmd) {
            VkBufferCopy cp{src.offset, 0u, bytes};
            ctx().table().vkCmdCopyBuffer(cmd, src.buffer, stg.handle(), 1u, &cp);
        });
        if (!st.ok()) return {};
        (void)stg.downloadHost(out.data(), bytes);
        return out;
    }

private:
    bool initialized_ = false;
    std::string initError_;
    bool forceCommon_ = false;
    bool spirvFromDir_ = false;
    std::unique_ptr<cynnl::vk::HeadlessHost> host_;
    cynrc::vk::SpirvLibrary spirv_;
    cynnl::vk::ExternalVkContext ext_{};
    cynnl::vk::VkContext ctx_;
};

} // namespace cynrc::vk::test

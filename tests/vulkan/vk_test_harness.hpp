// Copyright (c) 2026 CyNRC Contributors
// SPDX-License-Identifier: MIT

#pragma once

#include "cynnl/vk/buffer.hpp"
#include "cynnl/vk/context.hpp"

#include <algorithm>
#include <memory>
#include <string>
#include <vector>

namespace cynrc::vk::test {

// Host-side Vulkan 1.3 fixture that OWNS VkInstance & VkDevice and injects a
// non-owning ExternalVkContext into cynnl::vk::VkContext.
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
    [[nodiscard]] const cynnl::vk::VkContext& ctx() const noexcept { return *cynnlCtx_; }
    [[nodiscard]] VkQueue queue() const noexcept { return computeQueue_; }
    [[nodiscard]] VkCommandPool commandPool() const noexcept { return cmdPool_; }
    [[nodiscard]] const std::string& initError() const noexcept { return initError_; }

    template <typename T>
    cynnl::vk::GpuBuffer makeHostStorageBuffer(const std::vector<T>& data,
                                               VkBufferUsageFlags extraUsage = 0u) const {
        const VkDeviceSize bytes = std::max<VkDeviceSize>(16u, data.size() * sizeof(T));
        auto res = cynnl::vk::GpuBuffer::create(
            *cynnlCtx_, bytes,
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
            *cynnlCtx_, std::max<VkDeviceSize>(16u, bytes),
            VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_SRC_BIT |
                VK_BUFFER_USAGE_TRANSFER_DST_BIT,
            VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT);
        return res.ok() ? std::move(res.value()) : cynnl::vk::GpuBuffer{};
    }

    template <typename T>
    bool copyToDeviceBuffer(cynnl::vk::BufferSlice dst, const std::vector<T>& src) const {
        if (src.empty()) return true;
        auto stg = makeHostStorageBuffer(src);
        if (!stg.valid()) return false;
        const VkDeviceSize bytes = src.size() * sizeof(T);
        auto st = cynnl::vk::submitOneShot(*cynnlCtx_, computeQueue_, cmdPool_, [&](VkCommandBuffer cmd) {
            VkBufferCopy cp{0u, dst.offset, bytes};
            cynnlCtx_->table().vkCmdCopyBuffer(cmd, stg.handle(), dst.buffer, 1u, &cp);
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
        auto st = cynnl::vk::submitOneShot(*cynnlCtx_, computeQueue_, cmdPool_, [&](VkCommandBuffer cmd) {
            VkBufferCopy cp{src.offset, 0u, bytes};
            cynnlCtx_->table().vkCmdCopyBuffer(cmd, src.buffer, stg.handle(), 1u, &cp);
        });
        if (!st.ok()) return {};
        (void)stg.downloadHost(out.data(), bytes);
        return out;
    }

private:
    bool initialized_ = false;
    std::string initError_;
    VkInstance instance_ = VK_NULL_HANDLE;
    VkPhysicalDevice physicalDevice_ = VK_NULL_HANDLE;
    VkDevice device_ = VK_NULL_HANDLE;
    uint32_t computeQueueFamily_ = 0u;
    VkQueue computeQueue_ = VK_NULL_HANDLE;
    VkCommandPool cmdPool_ = VK_NULL_HANDLE;
    std::unique_ptr<cynnl::vk::VkContext> cynnlCtx_;
};

} // namespace cynrc::vk::test

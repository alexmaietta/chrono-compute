// SPDX-License-Identifier: BSD-3-Clause
#include <algorithm>
#include <charconv>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <deque>
#include <mutex>
#include <string>
#include <variant>
#include <vector>

#include <fmt/format.h>

#include "chrono_compute/device/backends/vulkan/device.h"
#include "chrono_compute/util/environment.h"
#include "chrono_compute/util/error.h"
#include "chrono_compute/util/log.h"

namespace chrono_compute::device::backends::vulkan {
namespace {

constexpr const char* kStallVariable = "CHRONO_COMPUTE_GPU_STALL_SECONDS";
constexpr uint32_t kDefaultStallSeconds = 300;
constexpr uint64_t kWaitSliceNanoseconds = 1'000'000'000;
constexpr VkMemoryBarrier2 kOrderAll{VK_STRUCTURE_TYPE_MEMORY_BARRIER_2,
                                     nullptr,
                                     VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT,
                                     VK_ACCESS_2_MEMORY_WRITE_BIT,
                                     VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT,
                                     VK_ACCESS_2_MEMORY_READ_BIT | VK_ACCESS_2_MEMORY_WRITE_BIT};
constexpr VkMemoryBarrier2 kRevealToHost{
    VK_STRUCTURE_TYPE_MEMORY_BARRIER_2,   nullptr,
    VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT, VK_ACCESS_2_MEMORY_WRITE_BIT,
    VK_PIPELINE_STAGE_2_HOST_BIT,         VK_ACCESS_2_HOST_READ_BIT};

std::chrono::seconds ReadStallLimit() {
    const std::string chosen = util::ReadEnvironmentVariable(kStallVariable);
    if (chosen.empty()) {
        return std::chrono::seconds(kDefaultStallSeconds);
    }

    uint32_t seconds = 0;
    const char* end = chosen.data() + chosen.size();
    const auto [parsedEnd, error] = std::from_chars(chosen.data(), end, seconds);
    if (error != std::errc() || parsedEnd != end) {
        throw util::Error(
            fmt::format("{} is \"{}\"; it must be a number of seconds, or 0 to wait forever",
                        kStallVariable, chosen));
    }
    return std::chrono::seconds(seconds);
}

constexpr Stages kUnmappedStages =
    Stages::AccelBuild | Stages::RayTracing | Stages::Vertex | Stages::Fragment | Stages::Host;

VkPipelineStageFlags2 MapStages(Stages stages) {
    if (Includes(stages, kUnmappedStages)) {
        util::ThrowUnimplemented("barriers around ray tracing, raster and host stages on Vulkan");
    }

    VkPipelineStageFlags2 mapped = VK_PIPELINE_STAGE_2_NONE;
    if (Includes(stages, Stages::Transfer)) {
        mapped |= VK_PIPELINE_STAGE_2_ALL_TRANSFER_BIT;
    }
    if (Includes(stages, Stages::Compute)) {
        mapped |= VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT;
    }
    return mapped;
}

struct BufferPlace {
    VkBuffer buffer = VK_NULL_HANDLE;
    VkDeviceSize offset = 0;
};

BufferPlace Place(const Location& location) {
    const Location root = location.allocation.get().Root();
    const auto& allocation = static_cast<const VulkanBuffer&>(root.allocation.get());
    return {allocation.buffer, root.offset + location.offset};
}

class CommandRecorder {
  public:
    CommandRecorder(const Context& context, VkCommandBuffer buffer)
        : m_context(context), m_buffer(buffer) {}

    void operator()(const CopyCommand& copy) const {
        const BufferPlace to = Place(copy.destination);
        const BufferPlace from = Place(copy.source);
        const VkBufferCopy region{from.offset, to.offset, copy.bytes};
        m_context.vk.vkCmdCopyBuffer(m_buffer, from.buffer, to.buffer, 1, &region);
    }

    void operator()(const FillCommand& fill) const {
        const BufferPlace to = Place(fill.destination);
        m_context.vk.vkCmdFillBuffer(m_buffer, to.buffer, to.offset, fill.bytes, fill.value);
    }

    void operator()(const LaunchCommand& launch) const {
        const auto& kernel = static_cast<const VulkanKernel&>(launch.kernel.get());
        m_context.vk.vkCmdBindPipeline(m_buffer, VK_PIPELINE_BIND_POINT_COMPUTE, kernel.pipeline);
        if (kernel.pushBytes > 0) {
            std::vector<std::byte> pushed(kernel.pushBytes);
            std::copy(launch.params.begin(), launch.params.end(), pushed.begin());
            m_context.vk.vkCmdPushConstants(m_buffer, m_context.layout, VK_SHADER_STAGE_COMPUTE_BIT,
                                            0, kernel.pushBytes, pushed.data());
        }
        Dispatch(launch.groups);
    }

    void operator()(const BarrierCommand& barrier) const {
        Order({VK_STRUCTURE_TYPE_MEMORY_BARRIER_2, nullptr, MapStages(barrier.before),
               VK_ACCESS_2_MEMORY_WRITE_BIT, MapStages(barrier.after),
               VK_ACCESS_2_MEMORY_READ_BIT | VK_ACCESS_2_MEMORY_WRITE_BIT});
    }

    void operator()(const GraphCommand& graph) const {
        for (const Command& command : graph.graph.get().commands) {
            std::visit(*this, command);
        }
    }

    void Order(const VkMemoryBarrier2& barrier) const {
        VkDependencyInfo dependency{VK_STRUCTURE_TYPE_DEPENDENCY_INFO};
        dependency.memoryBarrierCount = 1;
        dependency.pMemoryBarriers = &barrier;
        m_context.vk.vkCmdPipelineBarrier2(m_buffer, &dependency);
    }

  private:
    void Dispatch(const Groups& groups) const {
        const uint32_t* limit =
            m_context.properties.base.properties.limits.maxComputeWorkGroupCount;
        for (uint32_t z = 0; z < groups.z; z += std::min(limit[2], groups.z - z)) {
            for (uint32_t y = 0; y < groups.y; y += std::min(limit[1], groups.y - y)) {
                for (uint32_t x = 0; x < groups.x; x += std::min(limit[0], groups.x - x)) {
                    m_context.vk.vkCmdDispatchBase(
                        m_buffer, x, y, z, std::min(limit[0], groups.x - x),
                        std::min(limit[1], groups.y - y), std::min(limit[2], groups.z - z));
                }
            }
        }
    }

    const Context& m_context;
    VkCommandBuffer m_buffer;
};

struct QueueHandles {
    explicit QueueHandles(const Context& owner) : context(owner) {}
    QueueHandles(const QueueHandles&) = delete;
    QueueHandles& operator=(const QueueHandles&) = delete;

    ~QueueHandles() {
        if (pool != VK_NULL_HANDLE) {
            context.vk.vkDestroyCommandPool(context.device, pool, nullptr);
        }
        if (semaphore != VK_NULL_HANDLE) {
            context.vk.vkDestroySemaphore(context.device, semaphore, nullptr);
        }
    }

    const Context& context;
    VkSemaphore semaphore = VK_NULL_HANDLE;
    VkCommandPool pool = VK_NULL_HANDLE;
};

class VulkanQueue final : public BackendQueue, public BackendTimeline {
  public:
    VulkanQueue(const Context& context, QueueSlot& slot)
        : m_context(context), m_slot(slot), m_handles(context) {
        VkSemaphoreTypeCreateInfo timeline{VK_STRUCTURE_TYPE_SEMAPHORE_TYPE_CREATE_INFO};
        timeline.semaphoreType = VK_SEMAPHORE_TYPE_TIMELINE;
        VkSemaphoreCreateInfo semaphoreInfo{VK_STRUCTURE_TYPE_SEMAPHORE_CREATE_INFO};
        semaphoreInfo.pNext = &timeline;
        context.Check(context.vk.vkCreateSemaphore(context.device, &semaphoreInfo, nullptr,
                                                   &m_handles.semaphore),
                      "vkCreateSemaphore");

        VkCommandPoolCreateInfo poolInfo{VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO};
        poolInfo.flags = VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT;
        poolInfo.queueFamilyIndex = slot.family;
        context.Check(
            context.vk.vkCreateCommandPool(context.device, &poolInfo, nullptr, &m_handles.pool),
            "vkCreateCommandPool");
    }

    VulkanQueue(const VulkanQueue&) = delete;
    VulkanQueue& operator=(const VulkanQueue&) = delete;

    ~VulkanQueue() override {
        if (m_context.health.IsLost()) {
            return;
        }
        util::RunLoggingExceptions("waiting for a Vulkan queue to finish",
                                   [this] { Wait(m_submitted); });
    }

    BackendTimeline& Timeline() override {
        return *this;
    }

    uint64_t Submit(CommandList commands, std::vector<TimelinePoint> waits) override {
        m_context.health.ThrowIfLost();
        const std::lock_guard<std::mutex> lock(m_mutex);
        VkCommandBuffer buffer = TakeCommandBuffer();
        Record(buffer, commands);

        const uint64_t value = m_submitted + 1;
        std::vector<VkSemaphoreSubmitInfo> waited;
        for (const TimelinePoint& wait : waits) {
            const auto& other = static_cast<const VulkanQueue&>(wait.timeline.get());
            waited.push_back(DescribeTimelinePoint(other.m_handles.semaphore, wait.value));
        }
        const VkSemaphoreSubmitInfo signalled = DescribeTimelinePoint(m_handles.semaphore, value);
        VkCommandBufferSubmitInfo commandInfo{VK_STRUCTURE_TYPE_COMMAND_BUFFER_SUBMIT_INFO};
        commandInfo.commandBuffer = buffer;
        VkSubmitInfo2 submit{VK_STRUCTURE_TYPE_SUBMIT_INFO_2};
        submit.waitSemaphoreInfoCount = uint32_t(waited.size());
        submit.pWaitSemaphoreInfos = waited.data();
        submit.commandBufferInfoCount = 1;
        submit.pCommandBufferInfos = &commandInfo;
        submit.signalSemaphoreInfoCount = 1;
        submit.pSignalSemaphoreInfos = &signalled;
        {
            const std::lock_guard<std::mutex> slotLock(m_slot.mutex);
            m_context.Check(m_context.vk.vkQueueSubmit2(m_slot.queue, 1, &submit, VK_NULL_HANDLE),
                            "vkQueueSubmit2");
        }

        m_submitted = value;
        m_inFlight.push_back({value, buffer});
        return value;
    }

    uint64_t Completed() const override {
        m_context.health.ThrowIfLost();
        return ReadCounter();
    }

    void Wait(uint64_t value) override {
        static const std::chrono::seconds kStallLimit = ReadStallLimit();
        uint64_t progress = ReadCounter();
        auto progressed = std::chrono::steady_clock::now();
        for (;;) {
            m_context.health.ThrowIfLost();
            const VkResult result = WaitFor(value, kWaitSliceNanoseconds);
            if (result != VK_TIMEOUT) {
                m_context.Check(result, "vkWaitSemaphores");
                return;
            }

            const uint64_t reached = ReadCounter();
            const auto now = std::chrono::steady_clock::now();
            if (reached != progress) {
                progress = reached;
                progressed = now;
            }
            const bool stalled = kStallLimit.count() > 0 && now - progressed >= kStallLimit;
            if (stalled) {
                m_context.health.Lose(fmt::format(
                    "a Vulkan queue made no progress for {} seconds, so its device is presumed "
                    "lost; set {} to wait longer",
                    kStallLimit.count(), kStallVariable));
                m_context.health.ThrowIfLost();
            }
        }
    }

  private:
    struct InFlight {
        uint64_t value = 0;
        VkCommandBuffer buffer = VK_NULL_HANDLE;
    };

    static VkSemaphoreSubmitInfo DescribeTimelinePoint(VkSemaphore semaphore, uint64_t value) {
        VkSemaphoreSubmitInfo info{VK_STRUCTURE_TYPE_SEMAPHORE_SUBMIT_INFO};
        info.semaphore = semaphore;
        info.value = value;
        info.stageMask = VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT;
        return info;
    }

    VkResult WaitFor(uint64_t value, uint64_t timeoutNanoseconds) const {
        VkSemaphoreWaitInfo info{VK_STRUCTURE_TYPE_SEMAPHORE_WAIT_INFO};
        info.semaphoreCount = 1;
        info.pSemaphores = &m_handles.semaphore;
        info.pValues = &value;
        return m_context.vk.vkWaitSemaphores(m_context.device, &info, timeoutNanoseconds);
    }

    uint64_t ReadCounter() const {
        uint64_t value = 0;
        m_context.Check(
            m_context.vk.vkGetSemaphoreCounterValue(m_context.device, m_handles.semaphore, &value),
            "vkGetSemaphoreCounterValue");
        return value;
    }

    VkCommandBuffer TakeCommandBuffer() {
        const uint64_t completed = ReadCounter();
        while (!m_inFlight.empty() && m_inFlight.front().value <= completed) {
            m_idle.push_back(m_inFlight.front().buffer);
            m_inFlight.pop_front();
        }
        if (!m_idle.empty()) {
            VkCommandBuffer buffer = m_idle.back();
            m_idle.pop_back();
            return buffer;
        }

        VkCommandBufferAllocateInfo info{VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO};
        info.commandPool = m_handles.pool;
        info.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY;
        info.commandBufferCount = 1;
        VkCommandBuffer buffer = VK_NULL_HANDLE;
        m_context.Check(m_context.vk.vkAllocateCommandBuffers(m_context.device, &info, &buffer),
                        "vkAllocateCommandBuffers");
        return buffer;
    }

    void Record(VkCommandBuffer buffer, const CommandList& commands) const {
        VkCommandBufferBeginInfo begin{VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO};
        begin.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
        m_context.Check(m_context.vk.vkBeginCommandBuffer(buffer, &begin), "vkBeginCommandBuffer");

        const CommandRecorder recorder(m_context, buffer);
        recorder.Order(kOrderAll);
        for (const Command& command : commands) {
            std::visit(recorder, command);
        }
        recorder.Order(kRevealToHost);
        m_context.Check(m_context.vk.vkEndCommandBuffer(buffer), "vkEndCommandBuffer");
    }

    const Context& m_context;
    QueueSlot& m_slot;
    QueueHandles m_handles;
    std::mutex m_mutex;
    uint64_t m_submitted = 0;
    std::deque<InFlight> m_inFlight;
    std::vector<VkCommandBuffer> m_idle;
};

} // namespace

std::unique_ptr<BackendQueue> OpenQueue(const Context& context, QueueSlot& slot) {
    return std::make_unique<VulkanQueue>(context, slot);
}

} // namespace chrono_compute::device::backends::vulkan

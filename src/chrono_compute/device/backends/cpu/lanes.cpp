// SPDX-License-Identifier: BSD-3-Clause
#include "chrono_compute/device/backends/cpu/lanes.h"

#include <cstddef>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <vector>

#include "chrono_compute/device/backends/cpu/fiber.h"
#include "chrono_compute/device/kernels/host_runtime.h"

namespace chrono_compute::device::backends::cpu {
namespace {

constexpr size_t kGroupMemoryBytes = size_t(1) << 20;
constexpr size_t kGroupMemoryAlignment = 64;

[[noreturn]] void Abort(const char* message) {
    std::fprintf(stderr, "chrono_compute CPU backend: %s\n", message);
    std::abort();
}

class GroupArena {
  public:
    void Reset() {
        m_slots.clear();
        m_used = 0;
    }

    void* Claim(uint32_t id, size_t bytes) {
        for (const Slot& slot : m_slots) {
            if (slot.id == id) {
                if (slot.bytes != bytes) {
                    Abort("two group-shared arrays of different sizes share an id");
                }
                return m_memory.get() + slot.offset;
            }
        }

        const size_t offset =
            (m_used + kGroupMemoryAlignment - 1) / kGroupMemoryAlignment * kGroupMemoryAlignment;
        if (offset + bytes > kGroupMemoryBytes) {
            Abort("a group uses more than 1 MiB of group-shared memory");
        }
        if (!m_memory) {
            m_memory.reset(new std::byte[kGroupMemoryBytes]);
        }

        std::memset(m_memory.get() + offset, 0, bytes);
        m_slots.push_back({id, offset, bytes});
        m_used = offset + bytes;
        return m_memory.get() + offset;
    }

  private:
    struct Slot {
        uint32_t id = 0;
        size_t offset = 0;
        size_t bytes = 0;
    };

    std::unique_ptr<std::byte[]> m_memory;
    std::vector<Slot> m_slots;
    size_t m_used = 0;
};

class LaneScheduler {
  public:
    void Run(const CooperativeKernel& kernel, const Index3& group) {
        const Size3 size = kernel.groupSize;
        const uint32_t count = size.x * size.y * size.z;
        while (m_lanes.size() < count) {
            m_lanes.push_back(std::make_unique<FiberContext>(&LaneScheduler::RunLanes));
        }

        m_threads.clear();
        for (uint32_t z = 0; z < size.z; ++z) {
            for (uint32_t y = 0; y < size.y; ++y) {
                for (uint32_t x = 0; x < size.x; ++x) {
                    m_threads.push_back({group, {x, y, z}});
                }
            }
        }
        m_finished.assign(count, 0);
        m_arena.Reset();

        m_kernel = &kernel;
        for (uint32_t live = count; live > 0;) {
            live = 0;
            for (uint32_t lane = 0; lane < count; ++lane) {
                if (!m_finished[lane]) {
                    m_current = lane;
                    m_host.SwitchTo(*m_lanes[lane]);
                    live += m_finished[lane] ? 0 : 1;
                }
            }
        }
        m_kernel = nullptr;
    }

    void Sync() {
        RequireKernel("a group barrier ran outside a cooperative group");
        m_lanes[m_current]->SwitchTo(m_host);
    }

    void* Claim(uint32_t id, size_t bytes) {
        RequireKernel("group-shared memory was used outside a cooperative group");
        return m_arena.Claim(id, bytes);
    }

  private:
    [[noreturn]] static void RunLanes();

    const CooperativeKernel& RequireKernel(const char* misuse) const {
        if (!m_kernel) {
            Abort(misuse);
        }
        return *m_kernel;
    }

    FiberContext m_host;
    std::vector<std::unique_ptr<FiberContext>> m_lanes;
    std::vector<ThreadIndex> m_threads;
    std::vector<uint8_t> m_finished;
    GroupArena m_arena;
    const CooperativeKernel* m_kernel = nullptr;
    uint32_t m_current = 0;
};

LaneScheduler& GetLaneScheduler() {
    thread_local LaneScheduler scheduler;
    return scheduler;
}

void LaneScheduler::RunLanes() {
    for (;;) {
        LaneScheduler& lanes = GetLaneScheduler();
        const uint32_t lane = lanes.m_current;
        const CooperativeKernel& kernel =
            lanes.RequireKernel("a lane ran outside a cooperative group");
        kernel.runThread(lanes.m_threads[lane], kernel.params);
        lanes.m_finished[lane] = 1;
        lanes.m_lanes[lane]->SwitchTo(lanes.m_host);
    }
}

} // namespace

void RunCooperativeGroups(const CooperativeKernel& kernel, const GroupRange& groups) {
    for (uint32_t z = groups.begin.z; z < groups.end.z; ++z) {
        for (uint32_t y = groups.begin.y; y < groups.end.y; ++y) {
            for (uint32_t x = groups.begin.x; x < groups.end.x; ++x) {
                GetLaneScheduler().Run(kernel, {x, y, z});
            }
        }
    }
}

} // namespace chrono_compute::device::backends::cpu

namespace chrono_compute::device {

void HostGroupBarrier() {
    backends::cpu::GetLaneScheduler().Sync();
}

void* HostGroupMemory(uint32_t id, size_t bytes) {
    return backends::cpu::GetLaneScheduler().Claim(id, bytes);
}

} // namespace chrono_compute::device

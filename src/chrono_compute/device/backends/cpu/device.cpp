// SPDX-License-Identifier: BSD-3-Clause
#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <new>
#include <utility>

#ifdef _WIN32
#include <windows.h>
#else
#include <unistd.h>
#endif

#include <fmt/format.h>

#include "chrono_compute/device/backends/cpu/cpu.h"
#include "chrono_compute/device/backends/cpu/kernel.h"
#include "chrono_compute/device/backends/cpu/queue.h"
#include "chrono_compute/util/error.h"

namespace chrono_compute::device::backends::cpu {
namespace {

constexpr std::align_val_t kAlignment{256};

class HostAllocation final : public Allocation {
  public:
    HostAllocation(uint64_t size, MemoryType memory) : m_memory(Reserve(size)) {
        address = static_cast<uint64_t>(reinterpret_cast<uintptr_t>(m_memory));
        bytes = size;
        if (memory != MemoryType::Device) {
            host = {m_memory, size_t(size)};
        }
    }

    HostAllocation(const HostAllocation&) = delete;
    HostAllocation& operator=(const HostAllocation&) = delete;

    ~HostAllocation() override {
        ::operator delete(m_memory, kAlignment);
    }

  private:
    static std::byte* Reserve(uint64_t size) {
        const size_t reserved = std::max<size_t>(size_t(size), 1);
        try {
            auto* memory = static_cast<std::byte*>(::operator new(reserved, kAlignment));
            std::memset(memory, 0, reserved);
            return memory;
        } catch (const std::bad_alloc&) {
            throw util::OutOfMemoryError(fmt::format("the host has no {} bytes to spare", size));
        }
    }

    std::byte* m_memory;
};

class BorrowedAllocation final : public Allocation {
  public:
    BorrowedAllocation(util::Span<std::byte> memory, std::shared_ptr<void> keep)
        : m_keep(std::move(keep)) {
        address = static_cast<uint64_t>(reinterpret_cast<uintptr_t>(memory.data()));
        bytes = memory.size();
        host = memory;
    }

  private:
    std::shared_ptr<void> m_keep;
};

class CpuDevice final : public BackendDevice {
  public:
    std::shared_ptr<const Allocation> Allocate(uint64_t bytes, MemoryType memory) override {
        return std::make_shared<HostAllocation>(bytes, memory);
    }

    std::shared_ptr<const Allocation> Borrow(util::Span<std::byte> memory,
                                             std::shared_ptr<void> keep) override {
        return std::make_shared<BorrowedAllocation>(memory, std::move(keep));
    }

    std::unique_ptr<BackendQueue> CreateQueue() override {
        return std::make_unique<CpuQueue>();
    }

    std::shared_ptr<const BackendKernel> LoadKernel(const EmbeddedCode& code,
                                                    const EntryPointInfo& entry) override {
        return std::make_shared<CpuKernel>(code.host, entry.GroupSize());
    }
};

uint64_t ReadSystemMemory() {
#ifdef _WIN32
    MEMORYSTATUSEX status{};
    status.dwLength = sizeof(status);
    const uint64_t bytes = GlobalMemoryStatusEx(&status) ? uint64_t(status.ullTotalPhys) : 0;
#else
    const long pages = sysconf(_SC_PHYS_PAGES);
    const long pageBytes = sysconf(_SC_PAGESIZE);
    const uint64_t bytes = pages > 0 && pageBytes > 0 ? uint64_t(pages) * uint64_t(pageBytes) : 0;
#endif
    if (bytes == 0) {
        throw util::Error("the size of system memory can't be read");
    }
    return bytes;
}

} // namespace

std::vector<AdapterInfo> ListAdapters() {
    AdapterInfo adapter;
    adapter.backend = Backend::Cpu;
    adapter.name = "Host CPU";
    adapter.alias = "cpu";
    adapter.type = AdapterType::Cpu;
    adapter.memoryBytes = ReadSystemMemory();
    adapter.features = {Feature::HostMemoryAccess};
    adapter.limits.maxBufferBytes = adapter.memoryBytes;
    return {adapter};
}

std::unique_ptr<BackendDevice> CreateDevice(const AdapterInfo&) {
    return std::make_unique<CpuDevice>();
}

} // namespace chrono_compute::device::backends::cpu

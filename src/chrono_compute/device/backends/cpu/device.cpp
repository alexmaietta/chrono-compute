// SPDX-License-Identifier: BSD-3-Clause
#include <cstddef>
#include <cstdint>
#include <limits>
#include <new>
#include <utility>

#ifdef _WIN32
#include <windows.h>
#else
#include <sys/mman.h>
#include <unistd.h>
#endif

#include <fmt/format.h>

#include "chrono_compute/device/backends/cpu/cpu.h"
#include "chrono_compute/device/backends/cpu/kernel.h"
#include "chrono_compute/device/backends/cpu/lanes.h"
#include "chrono_compute/device/backends/cpu/queue.h"
#include "chrono_compute/device/memory/alignment.h"
#include "chrono_compute/util/error.h"

namespace chrono_compute::device::backends::cpu {
namespace {

constexpr std::align_val_t kAlignment{kAllocationAlignment};
constexpr uint64_t kMappedBytes = uint64_t(1) << 18;

std::byte* RequireMemory(void* memory, uint64_t size) {
    if (!memory) {
        throw util::OutOfMemoryError(fmt::format("the host has no {} bytes to spare", size));
    }
    return static_cast<std::byte*>(memory);
}

std::byte* AllocateHeap(uint64_t size) {
    return RequireMemory(::operator new(size_t(size), kAlignment, std::nothrow), size);
}

std::byte* MapZeroedPages(uint64_t size) {
#ifdef _WIN32
    void* memory = VirtualAlloc(nullptr, size_t(size), MEM_RESERVE | MEM_COMMIT, PAGE_READWRITE);
#else
    void* memory =
        mmap(nullptr, size_t(size), PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
    if (memory == MAP_FAILED) {
        memory = nullptr;
    }
#endif
    return RequireMemory(memory, size);
}

class HostAllocation : public Allocation {
  public:
    HostAllocation(const HostAllocation&) = delete;
    HostAllocation& operator=(const HostAllocation&) = delete;

  protected:
    HostAllocation(std::byte* memory, uint64_t size, MemoryType type) {
        address = static_cast<uint64_t>(reinterpret_cast<uintptr_t>(memory));
        bytes = size;
        if (type != MemoryType::Device) {
            host = {memory, size_t(size)};
        }
    }

    std::byte* Memory() const {
        return reinterpret_cast<std::byte*>(static_cast<uintptr_t>(address));
    }
};

class HeapAllocation final : public HostAllocation {
  public:
    HeapAllocation(uint64_t size, MemoryType type)
        : HostAllocation(AllocateHeap(size), size, type) {}

    ~HeapAllocation() override {
        ::operator delete(Memory(), kAlignment);
    }
};

class MappedAllocation final : public HostAllocation {
  public:
    MappedAllocation(uint64_t size, MemoryType type)
        : HostAllocation(MapZeroedPages(size), size, type) {
        zeroed = true;
    }

    ~MappedAllocation() override {
#ifdef _WIN32
        VirtualFree(Memory(), 0, MEM_RELEASE);
#else
        munmap(Memory(), size_t(bytes));
#endif
    }
};

class BorrowedAllocation final : public HostAllocation {
  public:
    BorrowedAllocation(util::Span<std::byte> memory, std::shared_ptr<void> keep)
        : HostAllocation(memory.data(), memory.size(), MemoryType::Shared),
          m_keep(std::move(keep)) {}

  private:
    std::shared_ptr<void> m_keep;
};

class CpuDevice final : public BackendDevice {
  public:
    explicit CpuDevice(Health& health) : m_health(health) {}

    std::shared_ptr<const Allocation> Allocate(uint64_t bytes, MemoryType memory) override {
        if (bytes >= kMappedBytes) {
            return std::make_shared<MappedAllocation>(bytes, memory);
        }
        return std::make_shared<HeapAllocation>(bytes, memory);
    }

    std::shared_ptr<const Allocation> Borrow(util::Span<std::byte> memory,
                                             std::shared_ptr<void> keep) override {
        return std::make_shared<BorrowedAllocation>(memory, std::move(keep));
    }

    std::unique_ptr<BackendQueue> CreateQueue(QueueKind) override {
        return std::make_unique<CpuQueue>(m_health);
    }

    std::shared_ptr<const BackendKernel> LoadKernel(const EmbeddedCode& code,
                                                    const EntryPointInfo& entry) override {
        return std::make_shared<CpuKernel>(code.host, entry.GroupSize());
    }

  private:
    Health& m_health;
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

class CpuProvider final : public BackendProvider {
  public:
    Backend Kind() const override {
        return Backend::Cpu;
    }

    KernelTarget Target() const override {
        return KernelTarget::Cpu;
    }

    std::vector<AdapterInfo> ListAdapters() const override;

    std::unique_ptr<BackendDevice> CreateDevice(const AdapterInfo&, Health& health) const override {
        return std::make_unique<CpuDevice>(health);
    }
};

std::vector<AdapterInfo> CpuProvider::ListAdapters() const {
    AdapterInfo adapter;
    adapter.backend = Backend::Cpu;
    adapter.name = "Host CPU";
    adapter.alias = "cpu";
    adapter.type = AdapterType::Cpu;
    adapter.addressSpace = AddressSpace::Host;
    adapter.memoryBytes = ReadSystemMemory();
    adapter.features = {
        Feature::HostMemoryAccess,     Feature::HostMemoryImport, Feature::Float64,
        Feature::Int64Atomics,         Feature::FloatAtomics,     Feature::DeterministicFloats,
        Feature::DeterministicDoubles, Feature::Storage8Bit,      Feature::Storage16Bit};
    adapter.limits.maxBufferBytes = adapter.memoryBytes;
    adapter.limits.maxParamBytes = std::numeric_limits<uint32_t>::max();
    adapter.limits.maxGroupThreads = uint32_t(kMaxCooperativeLanes);
    adapter.limits.waveSizes = {1};
    return {adapter};
}

} // namespace

const BackendProvider& GetProvider() {
    static const CpuProvider kProvider;
    return kProvider;
}

} // namespace chrono_compute::device::backends::cpu

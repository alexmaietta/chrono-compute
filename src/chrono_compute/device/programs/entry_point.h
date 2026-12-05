// SPDX-License-Identifier: BSD-3-Clause
#pragma once

#include <cstddef>
#include <cstdint>
#include <string_view>
#include <type_traits>

#include "chrono_compute/util/span.h"

namespace chrono_compute::device {

enum class KernelTarget : uint32_t { Spirv, Cuda, Hip, Metal, Cpu };

enum class Determinism : uint32_t { None, RunToRun, CrossBackend };

enum class ParamsPassing : uint32_t { ByValue, ByAddress };

struct Index3 {
    uint32_t x = 0;
    uint32_t y = 0;
    uint32_t z = 0;
};

struct GroupRange {
    Index3 begin;
    Index3 end;
};

struct ThreadIndex {
    Index3 group;
    Index3 thread;
};

enum class LaneSchedule : uint32_t { Sequential, Cooperative };

struct HostKernel {
    void (*runGroups)(const GroupRange& groups, void* params) = nullptr;
    void (*runThread)(const ThreadIndex& thread, void* params) = nullptr;
    LaneSchedule schedule = LaneSchedule::Sequential;
};

struct EmbeddedCode {
    KernelTarget target = KernelTarget::Spirv;
    Determinism determinism = Determinism::None;
    std::string_view entry;
    util::Span<const uint8_t> bytes;
    HostKernel host;
};

struct KernelModule {
    std::string_view name;
    std::string_view hash;
    util::Span<const EmbeddedCode> code;
};

struct Size3 {
    uint32_t x = 1;
    uint32_t y = 1;
    uint32_t z = 1;
};

struct NoParams {};

template <class P> constexpr size_t kParamBytes = std::is_empty_v<P> ? 0 : sizeof(P);

class EntryPointInfo {
  public:
    constexpr EntryPointInfo(const KernelModule& module, std::string_view name, size_t paramBytes,
                             Size3 groupSize, util::Span<const uint32_t> pointerOffsets,
                             ParamsPassing passing)
        : m_module(&module), m_name(name), m_paramBytes(paramBytes), m_groupSize(groupSize),
          m_pointerOffsets(pointerOffsets), m_passing(passing) {}

    const KernelModule& Module() const {
        return *m_module;
    }

    std::string_view Name() const {
        return m_name;
    }

    size_t ParamBytes() const {
        return m_paramBytes;
    }

    ParamsPassing Passing() const {
        return m_passing;
    }

    size_t PassedBytes() const {
        return m_passing == ParamsPassing::ByAddress ? sizeof(uint64_t) : m_paramBytes;
    }

    Size3 GroupSize() const {
        return m_groupSize;
    }

    util::Span<const uint32_t> PointerOffsets() const {
        return m_pointerOffsets;
    }

  private:
    const KernelModule* m_module;
    std::string_view m_name;
    size_t m_paramBytes;
    Size3 m_groupSize;
    util::Span<const uint32_t> m_pointerOffsets;
    ParamsPassing m_passing;
};

template <class P> class EntryPoint : public EntryPointInfo {
    static_assert(std::is_trivially_copyable_v<P>, "kernel params copy as bytes");

  public:
    using Params = P;

    constexpr EntryPoint(const KernelModule& module, std::string_view name, Size3 groupSize,
                         util::Span<const uint32_t> pointerOffsets = {},
                         ParamsPassing passing = ParamsPassing::ByValue)
        : EntryPointInfo(module, name, kParamBytes<P>, groupSize, pointerOffsets, passing) {}
};

template <class P> util::Span<const std::byte> AsParamBytes(const P& params) {
    return {reinterpret_cast<const std::byte*>(&params), kParamBytes<P>};
}

} // namespace chrono_compute::device

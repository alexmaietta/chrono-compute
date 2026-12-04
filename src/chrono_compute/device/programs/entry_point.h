// SPDX-License-Identifier: BSD-3-Clause
#pragma once

#include <cstddef>
#include <cstdint>
#include <string_view>
#include <type_traits>

#include "chrono_compute/util/span.h"

namespace chrono_compute::device {

enum class KernelTarget : uint32_t { Spirv, Cuda, Metal, Wgsl };

enum class Determinism : uint32_t { None, RunToRun, CrossBackend };

struct EmbeddedCode {
    KernelTarget target = KernelTarget::Spirv;
    Determinism determinism = Determinism::None;
    std::string_view entry;
    util::Span<const uint8_t> bytes;
    std::string_view reflection;
};

struct KernelModule {
    std::string_view name;
    std::string_view hash;
    util::Span<const EmbeddedCode> code;
};

struct NoParams {};

template <class P> constexpr size_t kParamBytes = std::is_empty_v<P> ? 0 : sizeof(P);

class EntryPointInfo {
  public:
    constexpr EntryPointInfo(const KernelModule& module, std::string_view name, size_t paramBytes)
        : m_module(&module), m_name(name), m_paramBytes(paramBytes) {}

    const KernelModule& Module() const {
        return *m_module;
    }

    std::string_view Name() const {
        return m_name;
    }

    size_t ParamBytes() const {
        return m_paramBytes;
    }

  private:
    const KernelModule* m_module;
    std::string_view m_name;
    size_t m_paramBytes;
};

template <class P> class EntryPoint : public EntryPointInfo {
    static_assert(std::is_trivially_copyable_v<P>, "kernel params copy as bytes");

  public:
    using Params = P;

    constexpr EntryPoint(const KernelModule& module, std::string_view name)
        : EntryPointInfo(module, name, kParamBytes<P>) {}
};

} // namespace chrono_compute::device

// SPDX-License-Identifier: BSD-3-Clause
#include "chrono_compute/device/backends/registry.h"

#include <algorithm>
#include <iterator>

#include <fmt/format.h>

#include "chrono_compute/device/backends/cpu/cpu.h"
#include "chrono_compute/util/error.h"

namespace chrono_compute::device::backends {
namespace {

constexpr BackendEntry kBackends[] = {
    {Backend::Cpu, KernelTarget::Cpu, &cpu::ListAdapters, &cpu::CreateDevice},
};

} // namespace

util::Span<const BackendEntry> ListBackends() {
    return kBackends;
}

const BackendEntry& FindBackend(Backend backend) {
    const auto found =
        std::find_if(std::begin(kBackends), std::end(kBackends),
                     [backend](const BackendEntry& entry) { return entry.backend == backend; });
    if (found == std::end(kBackends)) {
        throw util::UnsupportedError(
            fmt::format("this build has no {} backend", BackendName(backend)));
    }
    return *found;
}

} // namespace chrono_compute::device::backends

// SPDX-License-Identifier: BSD-3-Clause
#include "chrono_compute/device/backends/registry.h"

#include <algorithm>

#include <fmt/format.h>

#include "chrono_compute/device/backends/cpu/cpu.h"
#include "chrono_compute/device/backends/gpu/gpu.h"
#include "chrono_compute/device/backends/metal/metal.h"
#include "chrono_compute/device/backends/vulkan/vulkan.h"
#include "chrono_compute/util/error.h"

namespace chrono_compute::device::backends {

const ProviderList& ListProviders() {
    static const ProviderList kProviders = {cpu::GetProvider(), vulkan::GetProvider(),
                                            gpu::GetCudaProvider(), gpu::GetHipProvider(),
                                            metal::GetProvider()};
    return kProviders;
}

const BackendProvider& FindProvider(Backend backend) {
    const ProviderList& providers = ListProviders();
    const auto found = std::find_if(
        providers.begin(), providers.end(),
        [backend](const BackendProvider& provider) { return provider.Kind() == backend; });
    if (found == providers.end()) {
        throw util::UnsupportedError(
            fmt::format("this build has no {} backend", BackendName(backend)));
    }
    return *found;
}

} // namespace chrono_compute::device::backends

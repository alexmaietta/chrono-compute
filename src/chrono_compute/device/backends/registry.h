// SPDX-License-Identifier: BSD-3-Clause
#pragma once

#include <functional>
#include <vector>

#include "chrono_compute/device/adapter.h"
#include "chrono_compute/device/backends/backend.h"

namespace chrono_compute::device::backends {

using ProviderList = std::vector<std::reference_wrapper<const BackendProvider>>;

const ProviderList& ListProviders();

const BackendProvider& FindProvider(Backend backend);

} // namespace chrono_compute::device::backends

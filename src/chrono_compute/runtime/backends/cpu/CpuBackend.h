// SPDX-License-Identifier: BSD-3-Clause

#pragma once

#include <cstddef>
#include <memory>
#include <string>

#include "chrono_compute/runtime/backends/IDevice.h"

namespace chrono_compute {

inline constexpr const char* cpu_alias = "cpu";

const DeviceInfo& DescribeCpuDevice();
std::unique_ptr<IDevice> CreateCpuDevice();
size_t ReadFreeHostMemory();

}  // namespace chrono_compute

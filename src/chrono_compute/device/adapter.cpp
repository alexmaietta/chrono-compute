// SPDX-License-Identifier: BSD-3-Clause
#include "chrono_compute/device/adapter.h"

namespace chrono_compute::device {

std::string_view BackendName(Backend backend) {
    switch (backend) {
        case Backend::Cpu:
            return "cpu";
        case Backend::Vulkan:
            return "vulkan";
    }
    return "unknown";
}

std::string_view FeatureName(Feature feature) {
    switch (feature) {
        case Feature::HostMemoryAccess:
            return "HostMemoryAccess";
        case Feature::HostMemoryImport:
            return "HostMemoryImport";
        case Feature::Float64:
            return "Float64";
        case Feature::Int64Atomics:
            return "Int64Atomics";
        case Feature::FloatAtomics:
            return "FloatAtomics";
        case Feature::DeterministicFloats:
            return "DeterministicFloats";
        case Feature::DeterministicDoubles:
            return "DeterministicDoubles";
        case Feature::Storage8Bit:
            return "Storage8Bit";
        case Feature::Storage16Bit:
            return "Storage16Bit";
    }
    return "unknown";
}

} // namespace chrono_compute::device

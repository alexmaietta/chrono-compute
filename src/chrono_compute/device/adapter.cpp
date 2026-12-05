// SPDX-License-Identifier: BSD-3-Clause
#include "chrono_compute/device/adapter.h"

namespace chrono_compute::device {

std::string_view BackendName(Backend backend) {
    switch (backend) {
        case Backend::Cpu:
            return "cpu";
        case Backend::Vulkan:
            return "vulkan";
        case Backend::Cuda:
            return "cuda";
        case Backend::Hip:
            return "hip";
        case Backend::Metal:
            return "metal";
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
        case Feature::NativeGraphs:
            return "NativeGraphs";
        case Feature::ExternalMemory:
            return "ExternalMemory";
        case Feature::ExternalTimelines:
            return "ExternalTimelines";
        case Feature::Raster:
            return "Raster";
        case Feature::Present:
            return "Present";
        case Feature::MeshShaders:
            return "MeshShaders";
        case Feature::RayQuery:
            return "RayQuery";
        case Feature::AccelStructures:
            return "AccelStructures";
        case Feature::RayTracingPipeline:
            return "RayTracingPipeline";
        case Feature::OpacityMicromaps:
            return "OpacityMicromaps";
        case Feature::ClusterAccels:
            return "ClusterAccels";
        case Feature::PartitionedAccels:
            return "PartitionedAccels";
        case Feature::SphereAccels:
            return "SphereAccels";
        case Feature::CooperativeVectors:
            return "CooperativeVectors";
        case Feature::GpuTimestamps:
            return "GpuTimestamps";
        case Feature::SparseResidency:
            return "SparseResidency";
    }
    return "unknown";
}

} // namespace chrono_compute::device

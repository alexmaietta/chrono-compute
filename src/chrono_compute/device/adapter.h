// SPDX-License-Identifier: BSD-3-Clause
#pragma once

#include <array>
#include <bitset>
#include <cstddef>
#include <cstdint>
#include <initializer_list>
#include <optional>
#include <string>
#include <string_view>
#include <vector>

#include "chrono_compute/device_export.h"

namespace chrono_compute::device {

enum class Backend : uint32_t { Cpu, Vulkan, Cuda, Hip, Metal };

enum class Feature : uint32_t {
    HostMemoryAccess,
    HostMemoryImport,
    Float64,
    Int64Atomics,
    FloatAtomics,
    DeterministicFloats,
    DeterministicDoubles,
    Storage8Bit,
    Storage16Bit,
    NativeGraphs,
    ExternalMemory,
    ExternalTimelines,
    Raster,
    Present,
    MeshShaders,
    RayQuery,
    AccelStructures,
    RayTracingPipeline,
    OpacityMicromaps,
    ClusterAccels,
    PartitionedAccels,
    SphereAccels,
    CooperativeVectors,
    GpuTimestamps,
    SparseResidency,
};

inline constexpr size_t kFeatureCount = size_t(Feature::SparseResidency) + 1;

class Features {
  public:
    Features() = default;

    Features(std::initializer_list<Feature> features) {
        for (const Feature feature : features) {
            Add(feature);
        }
    }

    void Add(Feature feature) {
        m_bits.set(static_cast<size_t>(feature));
    }

    void Remove(Feature feature) {
        m_bits.reset(static_cast<size_t>(feature));
    }

    bool Has(Feature feature) const {
        return m_bits.test(static_cast<size_t>(feature));
    }

    bool HasAll(const Features& other) const {
        return (m_bits & other.m_bits) == other.m_bits;
    }

    Features Without(const Features& removed) const {
        Features remaining;
        remaining.m_bits = m_bits & ~removed.m_bits;
        return remaining;
    }

    friend bool operator==(const Features& a, const Features& b) {
        return a.m_bits == b.m_bits;
    }

    friend bool operator!=(const Features& a, const Features& b) {
        return a.m_bits != b.m_bits;
    }

  private:
    std::bitset<kFeatureCount> m_bits;
};

enum class AdapterType : uint32_t { Discrete, Integrated, Virtual, Cpu, Unknown };

enum class AddressSpace : uint32_t { Host, Device };

struct Limits {
    uint64_t maxBufferBytes = 0;
    uint32_t maxParamBytes = 0;
    uint32_t maxGroupThreads = 0;
    std::vector<uint32_t> waveSizes;
    uint32_t maxTextureSize1D = 0;
    uint32_t maxTextureSize2D = 0;
    uint32_t maxTextureSize3D = 0;
    uint32_t maxTextureSizeCube = 0;
    uint32_t maxTextureLayers = 0;
    uint32_t maxSamplers = 0;
};

inline constexpr size_t kUuidBytes = 16;
inline constexpr size_t kLuidBytes = 8;

struct AdapterInfo {
    Backend backend = Backend::Cpu;
    std::string name;
    std::string alias;
    AdapterType type = AdapterType::Unknown;
    AddressSpace addressSpace = AddressSpace::Device;
    std::array<uint8_t, kUuidBytes> uuid{};
    std::optional<std::array<uint8_t, kLuidBytes>> luid;
    std::string driverVersion;
    std::string pciBusId;
    uint64_t memoryBytes = 0;
    Features features;
    Limits limits;
};

CHRONO_COMPUTE_DEVICE_API std::vector<Backend> ListBackends();

CHRONO_COMPUTE_DEVICE_API std::string_view BackendName(Backend backend);

CHRONO_COMPUTE_DEVICE_API std::string_view FeatureName(Feature feature);

} // namespace chrono_compute::device

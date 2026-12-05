// SPDX-License-Identifier: BSD-3-Clause
#include <algorithm>
#include <optional>
#include <vector>

#include <gtest/gtest.h>

#include "chrono_compute/device/adapter.h"
#include "chrono_compute/device/device.h"
#include "chrono_compute/util/error.h"
#include "support/backends.h"
#include "support/support.h"

namespace chrono_compute::device {
namespace {

constexpr uint32_t kCpuCooperativeLanes = 1024;

TEST(Features, TrackWhichFeaturesArePresent) {
    Features features;
    EXPECT_FALSE(features.Has(Feature::HostMemoryAccess));

    features.Add(Feature::HostMemoryAccess);
    EXPECT_TRUE(features.Has(Feature::HostMemoryAccess));
    EXPECT_TRUE(features.HasAll({}));
    EXPECT_EQ(features, Features{Feature::HostMemoryAccess});

    features.Remove(Feature::HostMemoryAccess);
    EXPECT_EQ(features, Features{});
}

TEST(Features, SubtractWithheldFeatures) {
    const Features all = {Feature::HostMemoryAccess};
    EXPECT_FALSE(all.Without({Feature::HostMemoryAccess}).Has(Feature::HostMemoryAccess));
    EXPECT_EQ(all.Without({}), all);
    EXPECT_FALSE(Features{}.HasAll(all));
}

TEST(Adapter, NamesBackendsAndFeatures) {
    EXPECT_EQ(BackendName(Backend::Cpu), "cpu");
    EXPECT_EQ(BackendName(Backend::Cuda), "cuda");
    EXPECT_EQ(BackendName(Backend::Hip), "hip");
    EXPECT_EQ(BackendName(Backend::Metal), "metal");
    EXPECT_EQ(FeatureName(Feature::HostMemoryAccess), "HostMemoryAccess");
    EXPECT_EQ(FeatureName(Feature::DeterministicDoubles), "DeterministicDoubles");
    for (size_t feature = 0; feature < kFeatureCount; ++feature) {
        EXPECT_NE(FeatureName(Feature(feature)), "unknown") << feature;
    }
}

TEST(Adapter, BackendsWithoutAnImplementationListNoAdapters) {
    const std::vector<Backend> compiled = ListBackends();
    for (const Backend backend : {Backend::Cuda, Backend::Hip, Backend::Metal}) {
        EXPECT_NE(std::find(compiled.begin(), compiled.end(), backend), compiled.end())
            << BackendName(backend);
        EXPECT_TRUE(EnumerateAdapters(backend).empty()) << BackendName(backend);
        EXPECT_THROW(Device::Create({backend}), util::UnsupportedError) << BackendName(backend);
    }
}

TEST(Adapter, ListsEveryCompiledBackend) {
    const std::vector<Backend> backends = ListBackends();
    EXPECT_NE(std::find(backends.begin(), backends.end(), Backend::Cpu), backends.end());
    for (const AdapterInfo& adapter : EnumerateAdapters()) {
        EXPECT_NE(std::find(backends.begin(), backends.end(), adapter.backend), backends.end())
            << adapter.name;
    }
}

TEST(Adapter, TestedBackendsFollowTheTestBackendVariable) {
    {
        const test::ScopedEnvironment unset(test::kTestBackendVariable, std::nullopt);
        EXPECT_EQ(test::ListTestedBackends(), ListBackends());
    }
    {
        const test::ScopedEnvironment chosen(test::kTestBackendVariable, "CPU");
        EXPECT_EQ(test::ListTestedBackends(), std::vector<Backend>{Backend::Cpu});
    }
    {
        const test::ScopedEnvironment both(test::kTestBackendVariable, "vulkan,CPU");
        EXPECT_EQ(test::ListTestedBackends(),
                  (std::vector<Backend>{Backend::Vulkan, Backend::Cpu}));
    }

    const test::ScopedEnvironment unknown(test::kTestBackendVariable, "abacus");
    EXPECT_THROW(test::ListTestedBackends(), util::Error);
}

TEST(Adapter, CpuBackendOffersOneHostAdapter) {
    const std::vector<AdapterInfo> adapters = EnumerateAdapters(Backend::Cpu);
    ASSERT_EQ(adapters.size(), 1u);

    const AdapterInfo& cpu = adapters.front();
    EXPECT_EQ(cpu.backend, Backend::Cpu);
    EXPECT_EQ(cpu.alias, "cpu");
    EXPECT_EQ(cpu.type, AdapterType::Cpu);
    EXPECT_EQ(cpu.addressSpace, AddressSpace::Host);
    EXPECT_GT(cpu.memoryBytes, 0u);
    EXPECT_EQ(cpu.limits.maxBufferBytes, cpu.memoryBytes);
    EXPECT_EQ(cpu.limits.maxGroupThreads, kCpuCooperativeLanes);
    EXPECT_EQ(cpu.limits.waveSizes, std::vector<uint32_t>{1});
    EXPECT_EQ(cpu.limits.maxTextureSize2D, 0u);
    EXPECT_TRUE(cpu.features.HasAll({Feature::HostMemoryAccess, Feature::HostMemoryImport,
                                     Feature::Float64, Feature::Int64Atomics, Feature::FloatAtomics,
                                     Feature::DeterministicFloats, Feature::DeterministicDoubles,
                                     Feature::Storage8Bit, Feature::Storage16Bit}));
}

TEST(Adapter, EnumeratingEveryBackendIncludesTheCpu) {
    const std::vector<AdapterInfo> adapters = EnumerateAdapters();
    EXPECT_TRUE(std::any_of(adapters.begin(), adapters.end(),
                            [](const AdapterInfo& adapter) { return adapter.alias == "cpu"; }));
}

} // namespace
} // namespace chrono_compute::device

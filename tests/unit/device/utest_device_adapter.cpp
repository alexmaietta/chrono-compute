// SPDX-License-Identifier: BSD-3-Clause
#include <algorithm>
#include <vector>

#include <gtest/gtest.h>

#include "chrono_compute/device/adapter.h"
#include "chrono_compute/device/device.h"

namespace chrono_compute::device {
namespace {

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
    EXPECT_EQ(FeatureName(Feature::HostMemoryAccess), "HostMemoryAccess");
    EXPECT_EQ(FeatureName(Feature::DeterministicDoubles), "DeterministicDoubles");
    for (size_t feature = 0; feature < kFeatureCount; ++feature) {
        EXPECT_NE(FeatureName(Feature(feature)), "unknown") << feature;
    }
}

TEST(Adapter, CpuBackendOffersOneHostAdapter) {
    const std::vector<AdapterInfo> adapters = EnumerateAdapters(Backend::Cpu);
    ASSERT_EQ(adapters.size(), 1u);

    const AdapterInfo& cpu = adapters.front();
    EXPECT_EQ(cpu.backend, Backend::Cpu);
    EXPECT_EQ(cpu.alias, "cpu");
    EXPECT_EQ(cpu.type, AdapterType::Cpu);
    EXPECT_GT(cpu.memoryBytes, 0u);
    EXPECT_EQ(cpu.limits.maxBufferBytes, cpu.memoryBytes);
    EXPECT_TRUE(cpu.features.HasAll({Feature::HostMemoryAccess, Feature::HostMemoryImport,
                                     Feature::Float64, Feature::Int64Atomics, Feature::FloatAtomics,
                                     Feature::DeterministicDoubles, Feature::Storage8Bit,
                                     Feature::Storage16Bit}));
}

TEST(Adapter, EnumeratingEveryBackendIncludesTheCpu) {
    const std::vector<AdapterInfo> adapters = EnumerateAdapters();
    EXPECT_TRUE(std::any_of(adapters.begin(), adapters.end(),
                            [](const AdapterInfo& adapter) { return adapter.alias == "cpu"; }));
}

} // namespace
} // namespace chrono_compute::device

// SPDX-License-Identifier: BSD-3-Clause
#include <cstdint>
#include <limits>
#include <vector>

#include <gtest/gtest.h>

#include "chrono_compute/device/device.h"
#include "chrono_compute_device_tests/atomic.h"
#include "chrono_compute_device_tests/wave.h"
#include "support/backends.h"

namespace chrono_compute::device {
namespace {

using ::test::kernels::AtomicParams;
using ::test::kernels::WaveParams;

constexpr uint32_t kParallelThreads = 1u << 17;
constexpr uint32_t kSlots = 8;
constexpr uint32_t kClaimedSlots = 1000;
constexpr uint32_t kCountedGroups = 600;
constexpr uint32_t kWaveThreads = 3;

using Atomics = test::BackendTest;

CHRONO_COMPUTE_INSTANTIATE_BACKEND_TESTS(Atomics);

TEST_P(Atomics, AddsCountEveryThread) {
    const Ref<Device> device = GetDevice();
    const Ref<Buffer> slots = device->CreateBuffer(std::vector<uint32_t>(kSlots, 0));
    AtomicParams params{};
    params.words = slots->All();
    params.count = kParallelThreads;
    params.slots = kSlots;

    device->GetQueue().Launch(::test::kernels::CountSlots, Threads(kParallelThreads), params);

    EXPECT_EQ(device->GetQueue().ReadAsync(slots->All()).Values<uint32_t>(),
              std::vector<uint32_t>(kSlots, kParallelThreads / kSlots));
}

TEST_P(Atomics, MinMaxAndWideAddSeeEveryValue) {
    const Ref<Device> device = GetDevice();
    CHRONO_COMPUTE_SKIP_WITHOUT_FEATURE(*device, Feature::Int64Atomics);
    const Ref<Buffer> extremes = device->CreateBuffer(std::vector<int32_t>{
        std::numeric_limits<int32_t>::max(), std::numeric_limits<int32_t>::min()});
    const Ref<Buffer> total = device->CreateBuffer(std::vector<uint64_t>{0});
    AtomicParams params{};
    params.ints = extremes->All();
    params.wide = total->All();
    params.count = kParallelThreads;

    device->GetQueue().Launch(::test::kernels::TrackExtremes, Threads(kParallelThreads), params);

    const int32_t half = int32_t(kParallelThreads / 2);
    EXPECT_EQ(device->GetQueue().ReadAsync(extremes->All()).Values<int32_t>(),
              (std::vector<int32_t>{-half, half - 1}));
    EXPECT_EQ(device->GetQueue().ReadAsync(total->All()).Values<uint64_t>(),
              std::vector<uint64_t>{uint64_t(kParallelThreads) * (kParallelThreads - 1) / 2});
}

TEST_P(Atomics, CompareExchangeLetsOneThreadClaimEachSlot) {
    const Ref<Device> device = GetDevice();
    const Ref<Buffer> owners = device->CreateBuffer(std::vector<uint32_t>(kClaimedSlots, 0));
    const Ref<Buffer> claims = device->CreateBuffer(std::vector<int32_t>{0});
    AtomicParams params{};
    params.words = owners->All();
    params.ints = claims->All();
    params.count = kParallelThreads;
    params.slots = kClaimedSlots;

    device->GetQueue().Launch(::test::kernels::ClaimSlots, Threads(kParallelThreads), params);

    const std::vector<uint32_t> claimed =
        device->GetQueue().ReadAsync(owners->All()).Values<uint32_t>();
    for (uint32_t slot = 0; slot < kClaimedSlots; ++slot) {
        ASSERT_NE(claimed[slot], 0u) << "slot " << slot;
        EXPECT_EQ((claimed[slot] - 1) % kClaimedSlots, slot);
    }
    EXPECT_EQ(device->GetQueue().ReadAsync(claims->All()).Values<int32_t>(),
              std::vector<int32_t>{int32_t(kClaimedSlots)});
}

TEST_P(Atomics, FloatAddsCountExactlyWhileSumsStayExact) {
    const Ref<Device> device = GetDevice();
    CHRONO_COMPUTE_SKIP_WITHOUT_FEATURE(*device, Feature::FloatAtomics);
    const Ref<Buffer> total = device->CreateBuffer(std::vector<float>{0.0f});
    AtomicParams params{};
    params.floats = total->All();
    params.count = kParallelThreads;

    device->GetQueue().Launch(::test::kernels::SumOnes, Threads(kParallelThreads), params);

    EXPECT_EQ(device->GetQueue().ReadAsync(total->All()).Values<float>(),
              std::vector<float>{float(kParallelThreads)});
}

TEST_P(Atomics, GroupSharedCountersWorkAcrossLanes) {
    const Ref<Device> device = GetDevice();
    const uint32_t bins = ::test::kernels::kGroupBins;
    const Ref<Buffer> counts =
        device->CreateBuffer(std::vector<uint32_t>(kCountedGroups * bins, 0));
    AtomicParams params{};
    params.words = counts->All();

    device->GetQueue().Launch(::test::kernels::CountInGroups, Groups{kCountedGroups}, params);

    EXPECT_EQ(device->GetQueue().ReadAsync(counts->All()).Values<uint32_t>(),
              std::vector<uint32_t>(kCountedGroups * bins, ::test::kernels::kAtomicThreads / bins));
}

TEST(Waves, CpuWavesHoldOneLane) {
    const Ref<Device> device = Device::Create({Backend::Cpu});
    const uint32_t factCount = ::test::kernels::kWaveFacts;
    const Ref<Buffer> facts =
        device->CreateBuffer(std::vector<uint32_t>(kWaveThreads * factCount, 0));
    const Ref<Buffer> sums = device->CreateBuffer(std::vector<float>(kWaveThreads, 0.0f));

    device->GetQueue().Launch(::test::kernels::DescribeWaves, Threads(kWaveThreads),
                              WaveParams{facts->All(), sums->All(), kWaveThreads, 0});

    const std::vector<uint32_t> described =
        device->GetQueue().ReadAsync(facts->All()).Values<uint32_t>();
    const uint32_t last = kWaveThreads - 1;
    const std::vector<uint32_t> lastFacts(described.begin() + last * factCount, described.end());
    EXPECT_EQ(lastFacts, (std::vector<uint32_t>{1, 0, 1, 1, 1, last, last, last, 0}));
    EXPECT_EQ(device->GetQueue().ReadAsync(sums->All()).Values<float>(),
              (std::vector<float>{0.0f, 1.0f, 2.0f}));
}

} // namespace
} // namespace chrono_compute::device

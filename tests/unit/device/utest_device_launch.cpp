// SPDX-License-Identifier: BSD-3-Clause
#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <vector>

#include <gtest/gtest.h>

#include "chrono_compute/device/device.h"
#include "chrono_compute/device/runtime.h"
#include "chrono_compute/util/error.h"
#include "chrono_compute_device_tests/arithmetic.h"
#include "chrono_compute_device_tests/group.h"
#include "chrono_compute_device_tests/scale.h"
#include "support/backends.h"
#include "support/support.h"

namespace chrono_compute::device {
namespace {

using ::test::kernels::AddParams;
using ::test::kernels::AddScalar;
using ::test::kernels::AddTable;
using ::test::kernels::CopyParams;
using ::test::kernels::CopyValues;
using ::test::kernels::GroupParams;
using ::test::kernels::kTableAddends;
using ::test::kernels::ReverseTiles;
using ::test::kernels::SumGroups;
using ::test::kernels::TableParams;

constexpr uint32_t kParallelValues = (1u << 17) + 3;
constexpr uint32_t kSumThreads = 64;
constexpr uint32_t kSummedGroups = 600;
constexpr uint32_t kTileThreads = 64;

using Launches = test::BackendTest;

CHRONO_COMPUTE_INSTANTIATE_BACKEND_TESTS(Launches);

Ref<Buffer> CreateValues(Device& device, const std::vector<float>& values) {
    const Ref<Buffer> buffer = device.CreateBuffer({values.size() * sizeof(float)});
    device.GetQueue().Write(buffer->All(), values);
    return buffer;
}

TEST_P(Launches, RunsAKernelOverThreads) {
    const Ref<Device> device = GetDevice();
    CommandQueue& queue = device->GetQueue();
    const Ref<Buffer> values = CreateValues(*device, {1.0f, 2.0f, 3.0f});

    queue.Launch(AddScalar, Threads(3), {values->All(), 3, 0.5f});

    EXPECT_EQ(queue.ReadAsync(values->All()).Values<float>(),
              (std::vector<float>{1.5f, 2.5f, 3.5f}));
}

TEST_P(Launches, SplitsLargeGridsAcrossThreads) {
    const Ref<Device> device = GetDevice();
    CommandQueue& queue = device->GetQueue();
    const Ref<Buffer> values = CreateValues(*device, std::vector<float>(kParallelValues, 1.0f));

    queue.Launch(AddScalar, Threads(kParallelValues), {values->All(), kParallelValues, 1.0f});

    EXPECT_EQ(queue.ReadAsync(values->All()).Values<float>(),
              std::vector<float>(kParallelValues, 2.0f));
}

TEST_P(Launches, FindsPointersInNestedParams) {
    const Ref<Device> device = GetDevice();
    CommandQueue& queue = device->GetQueue();
    const Ref<Buffer> source = CreateValues(*device, {1.0f, 2.0f, 3.0f});
    const Ref<Buffer> destination = CreateValues(*device, {0.0f, 0.0f, 0.0f});
    const uint64_t word = sizeof(float);

    queue.Launch(CopyValues, Threads(2),
                 {2, 0, {source->Slice(word, 2 * word), destination->Slice(0, 2 * word)}});

    EXPECT_EQ(queue.ReadAsync(destination->All()).Values<float>(),
              (std::vector<float>{2.0f, 3.0f, 0.0f}));
}

TEST_P(Launches, PassesLargeParamsByAddress) {
    const Ref<Device> device = GetDevice();
    CommandQueue& queue = device->GetQueue();
    const uint32_t count = kTableAddends + 4;
    const Ref<Buffer> values = CreateValues(*device, std::vector<float>(count, 0.5f));
    TableParams params{values->All(), count};
    std::vector<float> expected(count);
    for (uint32_t i = 0; i < count; ++i) {
        params.addends[i % kTableAddends] = float(i % kTableAddends);
        expected[i] = 0.5f + float(i % kTableAddends);
    }

    queue.Launch(AddTable, Threads(count), params);

    EXPECT_EQ(queue.ReadAsync(values->All()).Values<float>(), expected);
}

TEST_P(Launches, KeepsPointedBuffersUntilItRuns) {
    const Ref<Device> device = CreateDevice();
    CommandQueue& queue = device->GetQueue();
    Ref<Buffer> values = device->CreateBuffer({sizeof(float)});
    const uint64_t before = device->MemoryUsage().allocatedBytes;

    queue.Launch(AddScalar, Threads(1), {values->All(), 1, 1.0f});
    values = nullptr;
    EXPECT_EQ(device->MemoryUsage().allocatedBytes, before);

    queue.WaitIdle();
    EXPECT_EQ(device->MemoryUsage().allocatedBytes, before - sizeof(float));
}

TEST_P(Launches, RefusesPointersOutsideTheDevice) {
    const Ref<Device> device = GetDevice();
    float host = 0.0f;
    const Ptr<float> outside(reinterpret_cast<uintptr_t>(&host));

    EXPECT_THROW(device->GetQueue().Launch(AddScalar, Threads(1), {outside, 1, 1.0f}), util::Error);
}

TEST_P(Launches, CopyQueuesRunNoKernels) {
    const Ref<Device> device = GetDevice();
    const Ref<Buffer> values = device->CreateBuffer({sizeof(float)});

    EXPECT_THROW(
        device->GetQueue(QueueKind::Copy).Launch(AddScalar, Threads(1), {values->All(), 1, 1.0f}),
        util::UnsupportedError);
}

TEST_P(Launches, RefusesParamsOfTheWrongSize) {
    const Ref<Device> device = GetDevice();
    const std::vector<std::byte> params(sizeof(AddParams) + 1);

    EXPECT_THROW(device->GetQueue().Launch(AddScalar, Threads(1), params), util::Error);
}

TEST_P(Launches, ZeroThreadsRecordNothing) {
    const Ref<Device> device = GetDevice();
    CommandQueue& queue = device->GetQueue();

    const Operation launched = queue.Launch(AddScalar, Threads(0), {Ptr<float>(), 0, 1.0f});

    EXPECT_EQ(launched.Value(), queue.Submitted());
}

TEST_P(Launches, FindsBuffersWhoseMemoryWasBorrowed) {
    const Ref<Device> device = GetDevice();
    CHRONO_COMPUTE_SKIP_WITHOUT_FEATURE(*device, Feature::HostMemoryAccess);
    CHRONO_COMPUTE_SKIP_WITHOUT_FEATURE(*device, Feature::HostMemoryImport);
    CommandQueue& queue = device->GetQueue();
    const Ref<Buffer> values = CreateValues(*device, {2.0f, 4.0f});
    queue.WaitIdle();

    Ref<Buffer> borrowed = device->Borrow(
        {reinterpret_cast<std::byte*>(static_cast<uintptr_t>(values->Address())), sizeof(float)});
    EXPECT_EQ(borrowed->Storage(), values->Storage());
    EXPECT_EQ(borrowed->Memory(), MemoryType::Device);
    borrowed.Reset();

    queue.Launch(::test::kernels::Scale, Threads(2), {values->All(), 2, 3.0f});
    EXPECT_EQ(queue.ReadAsync(values->All()).Values<float>(), (std::vector<float>{6.0f, 12.0f}));
}

TEST_P(Launches, FindsEachBorrowOfOneAddress) {
    const Ref<Device> device = GetDevice();
    CHRONO_COMPUTE_SKIP_WITHOUT_FEATURE(*device, Feature::HostMemoryImport);
    std::vector<float> host{1.0f, 2.0f};
    auto* bytes = reinterpret_cast<std::byte*>(host.data());
    const Ref<Buffer> first = device->Borrow({bytes, sizeof(float)});
    Ref<Buffer> wider = device->Borrow({bytes, host.size() * sizeof(float)});
    wider.Reset();

    device->GetQueue().Launch(AddScalar, Threads(1), {first->All(), 1, 1.0f});
    device->Synchronize();

    EXPECT_EQ(host, (std::vector<float>{2.0f, 2.0f}));
}

TEST_P(Launches, NeedsCodeAsDeterministicAsTheDevice) {
    DeviceDesc desc;
    desc.determinism = Determinism::CrossBackend;
    const Ref<Device> device = CreateDevice(desc);
    CHRONO_COMPUTE_SKIP_WITHOUT_FEATURE(*device, Feature::DeterministicFloats);
    CommandQueue& queue = device->GetQueue();
    const Ref<Buffer> values = CreateValues(*device, {2.0f});

    queue.Launch(::test::kernels::Scale, Threads(1), {values->All(), 1, 3.0f});

    EXPECT_EQ(queue.ReadAsync(values->All()).Values<float>(), std::vector<float>{6.0f});
    EXPECT_THROW(queue.Launch(AddScalar, Threads(1), {values->All(), 1, 1.0f}),
                 util::UnsupportedError);
}

TEST_P(Launches, BarriersOnlySeparateLaunchesSharingABuffer) {
    const Ref<Device> device = CreateDevice();
    CommandQueue& queue = device->GetQueue();
    const Ref<Buffer> first = device->CreateBuffer({sizeof(float)});
    const Ref<Buffer> second = device->CreateBuffer({sizeof(float)});

    queue.Launch(AddScalar, Threads(1), {first->All(), 1, 1.0f});
    queue.Launch(AddScalar, Threads(1), {second->All(), 1, 1.0f});
    queue.Launch(AddScalar, Threads(1), {first->All(), 1, 1.0f});
    queue.Flush();

    EXPECT_EQ(device->Traffic().barriers, 1u);
}

TEST_P(Launches, BarriersOrderEveryStageOnEitherSide) {
    const Ref<Device> device = CreateDevice();
    CommandQueue& queue = device->GetQueue();
    const Ref<Buffer> launched = CreateValues(*device, {1.0f});
    const Ref<Buffer> source = CreateValues(*device, {5.0f});
    const Ref<Buffer> staged = device->CreateBuffer({sizeof(float)});
    const Ref<Buffer> copied = device->CreateBuffer({sizeof(float)});
    queue.Flush();
    const uint64_t barriersBefore = device->Traffic().barriers;

    queue.Launch(AddScalar, Threads(1), {launched->All(), 1, 1.0f});
    queue.Copy(staged->All(), source->All());
    queue.Copy(copied->All(), staged->All());
    queue.Launch(AddScalar, Threads(1), {launched->All(), 1, 1.0f});
    queue.Flush();

    EXPECT_EQ(device->Traffic().barriers - barriersBefore, 1u);
    EXPECT_EQ(queue.ReadAsync(launched->All()).Values<float>(), std::vector<float>{3.0f});
    EXPECT_EQ(queue.ReadAsync(copied->All()).Values<float>(), std::vector<float>{5.0f});
}

TEST_P(Launches, RuntimeLaunchesOnTheCurrentQueue) {
    const Ref<Device> device = GetDevice();
    const ScopedDevice scope(device);
    const Ref<Buffer> values = CreateBuffer(std::vector<float>{1.0f});

    EXPECT_EQ(&Launch(AddScalar, Threads(1), {values->All(), 1, 1.0f}).Queue(),
              &device->GetQueue());
    EXPECT_EQ(Read<float>(values->All()), std::vector<float>{2.0f});
}

TEST_P(Launches, GroupsShareMemoryAcrossBarriers) {
    const Ref<Device> device = GetDevice();
    CommandQueue& queue = device->GetQueue();
    const uint32_t count = kSummedGroups * kSumThreads - 1;
    std::vector<float> values(count);
    for (uint32_t i = 0; i < count; ++i) {
        values[i] = float(i % kSumThreads);
    }
    const Ref<Buffer> input = CreateValues(*device, values);
    const Ref<Buffer> sums = device->CreateBuffer({kSummedGroups * sizeof(float)});

    queue.Launch(SumGroups, Threads(count), {input->All(), sums->All(), count, 0});

    const float fullGroup = float(kSumThreads * (kSumThreads - 1)) / 2.0f;
    std::vector<float> expected(kSummedGroups, fullGroup);
    expected.back() = fullGroup - float(kSumThreads - 1);
    EXPECT_EQ(queue.ReadAsync(sums->All()).Values<float>(), expected);
}

TEST_P(Launches, CooperativeLanesFollowTwoDimensionalGroups) {
    const Ref<Device> device = GetDevice();
    CommandQueue& queue = device->GetQueue();
    std::vector<float> values(2 * kTileThreads);
    for (uint32_t i = 0; i < values.size(); ++i) {
        values[i] = float(i);
    }
    const Ref<Buffer> input = CreateValues(*device, values);
    const Ref<Buffer> reversed = device->CreateBuffer({values.size() * sizeof(float)});

    queue.Launch(ReverseTiles, Groups{2, 1, 1}, {input->All(), reversed->All(), 0, 0});

    std::vector<float> expected(values.size());
    for (uint32_t i = 0; i < values.size(); ++i) {
        const uint32_t tile = i / kTileThreads;
        expected[i] = float(tile * kTileThreads + kTileThreads - 1 - i % kTileThreads);
    }
    EXPECT_EQ(queue.ReadAsync(reversed->All()).Values<float>(), expected);
}

TEST(Launch, RefusesCooperativeGroupsLargerThanTheCpuRuns) {
    const Ref<Device> device = Device::Create({Backend::Cpu});
    const Ref<Buffer> values = device->CreateBuffer({sizeof(float)});
    const EntryPoint<GroupParams> oversized(SumGroups.Module(), SumGroups.Name(), {2048, 1, 1},
                                            SumGroups.PointerOffsets());

    EXPECT_THROW(
        device->GetQueue().Launch(oversized, Threads(1), {values->All(), values->All(), 1, 0}),
        util::UnsupportedError);
}

size_t CountFiles(const std::filesystem::path& directory) {
    size_t count = 0;
    for (const std::filesystem::directory_entry& entry :
         std::filesystem::recursive_directory_iterator(directory)) {
        count += entry.is_regular_file() ? 1 : 0;
    }
    return count;
}

std::vector<float> AddOnFreshVulkanDevice() {
    const Ref<Device> device = Device::Create({Backend::Vulkan});
    const Ref<Buffer> values = CreateValues(*device, {1.0f});
    device->GetQueue().Launch(AddScalar, Threads(1), {values->All(), 1, 1.0f});
    return device->GetQueue().ReadAsync(values->All()).Values<float>();
}

TEST(Launch, VulkanDevicesKeepTheirPipelinesInTheCacheDirectory) {
    if (EnumerateAdapters(Backend::Vulkan).empty()) {
        GTEST_SKIP() << "no Vulkan adapter";
    }
    const test::TemporaryDirectory cache("chrono_compute_pipelines");
    const test::ScopedEnvironment chosen("CHRONO_COMPUTE_CACHE_DIR", cache.Path().string());

    const std::vector<float> compiled = AddOnFreshVulkanDevice();
    const size_t savedAfterCompiling = CountFiles(cache.Path());
    const std::vector<float> reloaded = AddOnFreshVulkanDevice();

    EXPECT_EQ(compiled, std::vector<float>{2.0f});
    EXPECT_EQ(reloaded, std::vector<float>{2.0f});
    EXPECT_EQ(savedAfterCompiling, 1u);
    EXPECT_EQ(CountFiles(cache.Path()), 1u);
}

} // namespace
} // namespace chrono_compute::device

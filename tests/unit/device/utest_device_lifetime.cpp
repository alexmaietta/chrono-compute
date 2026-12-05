// SPDX-License-Identifier: BSD-3-Clause
#include <array>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <functional>
#include <memory>
#include <vector>

#include <gtest/gtest.h>

#include "chrono_compute/device/device.h"
#include "chrono_compute_device_tests/arithmetic.h"
#include "support/backends.h"

namespace chrono_compute::device {
namespace {

using ::test::kernels::AddScalar;

constexpr uint64_t kBytes = 64;
constexpr uint32_t kFloats = kBytes / sizeof(float);
constexpr int kRepeats = 32;
constexpr int kBurstUploads = 32;
constexpr uint64_t kBurstUploadBytes = 600 * 1024;
constexpr uint64_t kBurstReserveLimit = uint64_t(8) << 20;

struct QueueOperation {
    const char* name;
    std::function<void(CommandQueue& queue, const BufferRange& target)> run;
};

std::array<std::byte, kBytes> g_callerMemory;

std::vector<QueueOperation> ListQueueOperations() {
    return {
        {"Write",
         [](CommandQueue& queue, const BufferRange& target) {
             queue.Write(target, std::vector<std::byte>(kBytes));
         }},
        {"Copy",
         [](CommandQueue& queue, const BufferRange& target) {
             queue.Copy(target, queue.GetDevice().CreateBuffer({kBytes})->All());
         }},
        {"Fill", [](CommandQueue& queue, const BufferRange& target) { queue.Fill(target, 1); }},
        {"Scratch", [](CommandQueue& queue,
                       const BufferRange& target) { queue.Copy(queue.Scratch(kBytes), target); }},
        {"Download",
         [](CommandQueue& queue, const BufferRange& target) { queue.ReadAsync(target); }},
        {"DownloadSeveral",
         [](CommandQueue& queue, const BufferRange& target) {
             const BufferRange halves[] = {target.Slice(0, kBytes / 2),
                                           target.Slice(kBytes / 2, kBytes / 2)};
             queue.ReadAsync(halves);
         }},
        {"ReadIntoCallerMemory",
         [](CommandQueue& queue, const BufferRange& target) {
             queue.ReadAsync(target, g_callerMemory);
         }},
        {"Launch",
         [](CommandQueue& queue, const BufferRange& target) {
             queue.Launch(AddScalar, Threads(kFloats), {target, kFloats, 1.0f});
         }},
        {"LaunchGraph",
         [](CommandQueue& queue, const BufferRange& target) {
             const Ref<Graph> graph = queue.Capture([&target](CommandQueue& recorder) {
                 recorder.Launch(AddScalar, Threads(kFloats), {target, kFloats, 1.0f});
             });
             queue.Launch(*graph);
         }},
    };
}

std::vector<Features> ListWithheldFeatures() {
    return {Features{}, Features{Feature::HostMemoryAccess}};
}

class Lifetime : public test::BackendTest {
  protected:
    Ref<Device> CreateDeviceWithout(const Features& withheld) const {
        DeviceDesc desc;
        desc.withheld = withheld;
        return CreateDevice(desc);
    }
};

TEST_P(Lifetime, EveryOperationLetsItsDeviceGo) {
    CHRONO_COMPUTE_SKIP_WITHOUT_FEATURE(GetDevice()->Adapter().features, Feature::HostMemoryImport);
    for (const Features& withheld : ListWithheldFeatures()) {
        for (const QueueOperation& operation : ListQueueOperations()) {
            std::vector<std::byte> memory(kBytes);
            const std::shared_ptr<int> keep = std::make_shared<int>();
            {
                const Ref<Device> device = CreateDeviceWithout(withheld);
                CommandQueue& queue = device->GetQueue();
                operation.run(queue, device->Borrow(memory, keep)->All());
                queue.Flush();
            }

            EXPECT_EQ(keep.use_count(), 1) << operation.name << ", withholding host memory access "
                                           << withheld.Has(Feature::HostMemoryAccess);
        }
    }
}

TEST_P(Lifetime, RepeatedOperationsHoldMemorySteady) {
    for (const Features& withheld : ListWithheldFeatures()) {
        for (const QueueOperation& operation : ListQueueOperations()) {
            const Ref<Device> device = CreateDeviceWithout(withheld);
            CommandQueue& queue = device->GetQueue();
            const Ref<Buffer> target = device->CreateBuffer({kBytes});
            operation.run(queue, target->All());
            device->Synchronize();
            const MemoryStats settled = device->MemoryUsage();

            for (int repeat = 0; repeat < kRepeats; ++repeat) {
                operation.run(queue, target->All());
                device->Synchronize();
            }

            const MemoryStats repeated = device->MemoryUsage();
            EXPECT_EQ(repeated.allocatedBytes, settled.allocatedBytes) << operation.name;
            EXPECT_EQ(repeated.reservedBytes, settled.reservedBytes) << operation.name;
        }
    }
}

TEST_P(Lifetime, ReleasesStagingMemoryAfterABurst) {
    const Ref<Device> device = CreateDevice();
    CommandQueue& queue = device->GetQueue();
    {
        std::vector<BufferRange> burst;
        burst.reserve(kBurstUploads);
        for (int upload = 0; upload < kBurstUploads; ++upload) {
            burst.push_back(queue.Upload(std::vector<std::byte>(kBurstUploadBytes)));
        }
    }
    device->Synchronize();

    queue.Upload(std::vector<std::byte>(kBurstUploadBytes));
    EXPECT_LE(device->MemoryUsage().reservedBytes, kBurstReserveLimit);
}

CHRONO_COMPUTE_INSTANTIATE_BACKEND_TESTS(Lifetime);

void WriteThroughSharedDevices(const std::vector<Backend>& backends) {
    for (const Backend backend : backends) {
        if (EnumerateAdapters(backend).empty()) {
            continue;
        }
        const Ref<Device> device = Device::Get(backend);
        const Ref<Buffer> buffer = device->CreateBuffer({kBytes});
        device->GetQueue().Write(buffer->All(), std::vector<std::byte>(kBytes));
    }
}

TEST(LifetimeDeathTest, SharedDevicesLetTheProcessExitAfterBackendsLoadedLater) {
    GTEST_FLAG_SET(death_test_style, "threadsafe");
    std::vector<Backend> cpuFirst = test::ListTestedBackends();
    cpuFirst.insert(cpuFirst.begin(), Backend::Cpu);

    EXPECT_EXIT(
        {
            WriteThroughSharedDevices(cpuFirst);
            std::exit(0);
        },
        testing::ExitedWithCode(0), "");
}

} // namespace
} // namespace chrono_compute::device

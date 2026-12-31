// SPDX-License-Identifier: BSD-3-Clause

#include <cstdint>
#include <map>
#include <string>
#include <vector>

#include <gtest/gtest.h>

#include "chrono_compute/runtime/array/Array.h"
#include "chrono_compute/runtime/array/IndexedArray.h"
#include "chrono_compute/runtime/core/Error.h"
#include "chrono_compute/runtime/device/Device.h"
#include "chrono_compute/runtime/device/Stream.h"
#include "chrono_compute/runtime/module/Launch.h"
#include "chrono_compute/runtime/module/Module.h"
#include "support/DeviceTest.h"

using namespace chrono_compute;

using DEVICE_device = DeviceTest;

TEST_F(DEVICE_device, numbers_the_devices_of_each_backend_from_zero_except_the_cpu)
{
    const std::vector<Device> devices = GetDevices();

    ASSERT_FALSE(devices.empty());
    std::map<std::string, int> counts;
    for (const Device& device : devices)
    {
        const std::string& alias = device.GetAlias();
        const std::string backend = alias.substr(0, alias.find(':'));
        const bool is_cpu_backend = device.GetBackendKind() == BackendKind::Cpu;
        const std::string number = is_cpu_backend ? "" : ":" + std::to_string(counts[backend]);
        ++counts[backend];
        EXPECT_EQ(alias, backend + number);
        EXPECT_GT(device.GetFreeMemory(), 0u);
        EXPECT_LE(device.GetFreeMemory(), device.GetTotalMemory());
    }
    EXPECT_EQ(counts["cpu"], 1);
}

TEST_F(DEVICE_device, gives_the_same_device_for_its_alias)
{
    EXPECT_EQ(chrono_compute::GetDevice(GetDevice().GetAlias()), GetDevice());
}

TEST_F(DEVICE_device, takes_a_backend_name_for_its_first_device)
{
    const std::string& alias = GetDevice().GetAlias();
    const std::string backend = alias.substr(0, alias.find(':'));
    const std::string first = backend == "cpu" ? backend : backend + ":0";

    EXPECT_EQ(chrono_compute::GetDevice(backend).GetAlias(), first);
}

TEST_F(DEVICE_device, rejects_unknown_aliases)
{
    EXPECT_THROW(chrono_compute::GetDevice("cuda:99"), ArgumentError);
    EXPECT_THROW(chrono_compute::GetDevice("vulkan:99"), ArgumentError);
    EXPECT_THROW(chrono_compute::GetDevice("cud"), ArgumentError);
}

TEST_F(DEVICE_device, finishes_work_on_all_of_its_streams)
{
    const Stream first(GetDevice());
    const Stream second(GetDevice());
    Zeros<int32_t>({16}, first);
    Zeros<int32_t>({16}, second);

    GetDevice().Synchronize();

    EXPECT_TRUE(first.IsComplete());
    EXPECT_TRUE(second.IsComplete());
}

TEST_F(DEVICE_device, rejects_a_stream_from_another_device)
{
    const std::vector<Device> devices = GetDevices();
    if (devices.size() < 2)
        GTEST_SKIP() << "Needs a second device";

    Array<int32_t> values = Empty<int32_t>({4}, devices[0]);

    EXPECT_THROW(values.Zero(devices[1].GetStream()), ArgumentError);
    EXPECT_THROW(
        Zeros<int32_t>({4}, devices[1].GetStream()).List(devices[0].GetStream()), ArgumentError
    );
}

TEST_F(DEVICE_device, makes_its_device_current_within_its_scope)
{
    const Device other = GetDevices().back();

    {
        const ScopedDevice scope(other);
        EXPECT_EQ(chrono_compute::GetDevice(), other);
    }

    EXPECT_EQ(chrono_compute::GetDevice(), GetDevice());
}

TEST_F(DEVICE_device, knows_which_devices_share_its_gpu)
{
    const Device cpu = chrono_compute::GetDevice("cpu");

    EXPECT_TRUE(GetDevice().IsOnSameGpu(GetDevice()));
    EXPECT_EQ(GetDevice().IsOnSameGpu(cpu), GetDevice() == cpu);
    for (const Device& other : GetDevices())
    {
        EXPECT_EQ(GetDevice().IsOnSameGpu(other), other.IsOnSameGpu(GetDevice()));
        EXPECT_LE(GetDevice().SharesMemory(other), GetDevice().IsOnSameGpu(other));
    }
}

namespace {

constexpr const char* stray_kernels = R"slang(
#include "chrono_compute/runtime/types/ArrayView.h"

[shader("compute")]
[numthreads(64, 1, 1)]
void ShiftRight(uniform ArrayView<int> values, uint3 thread: SV_DispatchThreadID)
{
    int i = int(thread.x);
    if (i < Length(values))
        values[i + 1] = 7;
}

[shader("compute")]
[numthreads(64, 1, 1)]
void MarkNextRow(uniform ArrayView<int, 2> grid, uint3 thread: SV_DispatchThreadID)
{
    int i = int(thread.x);
    if (i < Length(grid))
        grid[i + 1][0] = 7;
}

[shader("compute")]
[numthreads(64, 1, 1)]
void MarkSelected(uniform IndexedArrayView<int> values, uniform int count, uint3 thread: SV_DispatchThreadID)
{
    int i = int(thread.x);
    if (i < count)
        values[i] = 7;
}
)slang";

class DEVICE_index_faults : public DeviceTest {
  protected:
    void SetUp() override
    {
        SetKernelMode(KernelMode::Debug);
    }

    void TearDown() override
    {
        SetKernelMode(KernelMode::Release);
    }

    static Kernel GetKernel(const char* name)
    {
        return Module(stray_kernels).GetKernel(name);
    }
};

}  // namespace

TEST_F(DEVICE_index_faults, reports_a_stray_write_and_leaves_memory_past_the_view_alone)
{
    const Stream stream = GetStream();
    const Array<int32_t> values(std::vector<int32_t>{0, 1, 2, 3}, stream);
    const AnyArray first_three = static_cast<const AnyArray&>(values)[{ArraySlice{0, 3}}];

    Launch(GetKernel("ShiftRight"), {3, 1, 1}, {first_three}, stream);

    try
    {
        stream.Synchronize();
        FAIL() << "The stray write went unreported";
    }
    catch (const IndexError& error)
    {
        EXPECT_STREQ(error.what(), "ShiftRight indexed axis 0 at 3, outside its extent of 3");
    }
    EXPECT_EQ(values.List(stream), (std::vector<int32_t>{0, 7, 7, 3}));
}

TEST_F(DEVICE_index_faults, reports_a_stray_sub_array_once)
{
    const Stream stream = GetStream();
    const Array<int32_t, 2> grid = Zeros<int32_t, 2>({2, 2}, stream);

    Launch(GetKernel("MarkNextRow"), {2, 1, 1}, {grid}, stream);

    EXPECT_THROW(stream.Synchronize(), IndexError);
    EXPECT_NO_THROW(stream.Synchronize());
    EXPECT_EQ(grid.List(stream), (std::vector<int32_t>{0, 0, 7, 0}));
}

TEST_F(DEVICE_index_faults, checks_positions_against_the_indexed_shape)
{
    const Stream stream = GetStream();
    const Array<int32_t> values = Zeros<int32_t>({3}, stream);
    const IndexedArray selected(
        values, {Array<int32_t>(std::vector<int32_t>{2, 0}, stream)}, stream
    );

    Launch(GetKernel("MarkSelected"), {3, 1, 1}, {selected, int32_t{3}}, stream);

    EXPECT_THROW(stream.Synchronize(), IndexError);
    EXPECT_EQ(values.List(stream), (std::vector<int32_t>{7, 0, 7}));
}

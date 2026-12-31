// SPDX-License-Identifier: BSD-3-Clause

#include <chrono>
#include <cstdint>
#include <future>
#include <memory>
#include <optional>
#include <string>
#include <vector>

#include <gtest/gtest.h>

#include "chrono_compute/runtime/array/Array.h"
#include "chrono_compute/runtime/core/Error.h"
#include "chrono_compute/runtime/core/Library.h"
#include "chrono_compute/runtime/interop/Cuda.h"
#include "chrono_compute/runtime/interop/Vulkan.h"
#include "support/DeviceTest.h"

using namespace chrono_compute;

namespace {

class INTEROP_cuda : public DeviceTest {
  protected:
    void SetUp() override
    {
        if (!cuda::FindOrdinal(GetDevice()))
            GTEST_SKIP() << "Needs a device CUDA or HIP can use";
    }

    static Device GetDriverDevice()
    {
        const bool is_hip = cuda::FindDriver(GetDevice()) == BackendKind::Hip;
        const std::string ordinal = std::to_string(*cuda::FindOrdinal(GetDevice()));
        return chrono_compute::GetDevice((is_hip ? "hip:" : "cuda:") + ordinal);
    }
};

class INTEROP_cuda_native : public DeviceTest {
  protected:
    void SetUp() override
    {
        const BackendKind kind = GetDevice().GetBackendKind();
        if (kind != BackendKind::Cuda && kind != BackendKind::Hip)
            GTEST_SKIP() << "Needs a CUDA or HIP device";
    }
};

class BlockedStream {
  public:
    explicit BlockedStream(const Stream& stream)
        : m_stream(stream),
          m_released(m_release.get_future())
    {
        using HostFunction = void (*)(void*);
        const Library driver("libcuda.so.1");
        const auto launch =
            driver.GetFunction<int(uint64_t, HostFunction, void*)>("cuLaunchHostFunc");
        const auto wait = [](void* released) {
            static_cast<std::future<void>*>(released)->wait_for(std::chrono::seconds(5));
        };
        EXPECT_EQ(launch(cuda::GetStreamHandle(stream), wait, &m_released), 0);
    }

    ~BlockedStream()
    {
        m_release.set_value();
        m_stream.Synchronize();
    }

  private:
    Stream m_stream;
    std::promise<void> m_release;
    std::future<void> m_released;
};

}  // namespace

TEST_F(INTEROP_cuda, copies_memory_into_a_mapped_buffer)
{
    const Stream stream = GetStream();
    const Array<int32_t> source({1, 2, 3}, stream);
    Array<int32_t> target = Zeros<int32_t>({3}, stream);
    stream.Synchronize();

    const cuda::MappedBuffer mapped_source(source.GetBuffer());
    const cuda::MappedBuffer mapped_target(target.GetBuffer());

    const Stream native = Stream(GetDriverDevice());
    const uint64_t handle = cuda::GetStreamHandle(native);
    mapped_target.CopyFrom(mapped_source.GetPtr(), 3 * sizeof(int32_t), handle);
    cuda::WaitForStream(stream, handle);

    EXPECT_EQ(target.List(stream), (std::vector<int32_t>{1, 2, 3}));
    EXPECT_EQ(mapped_source.GetOrdinal(), cuda::FindOrdinal(GetDevice()));
}

TEST_F(INTEROP_cuda, maps_buffers_of_one_memory_block_together)
{
    constexpr size_t size = 256;
    const Buffer first(GetDevice(), size);
    const Buffer second(GetDevice(), size);

    const cuda::MappedBuffer mapped_first(first);
    const cuda::MappedBuffer mapped_second(second);

    EXPECT_EQ(
        mapped_second.GetPtr() - mapped_first.GetPtr(), second.GetAddress() - first.GetAddress()
    );
}

TEST_F(INTEROP_cuda, keeps_dropped_memory_until_cuda_is_done_with_it)
{
    if (cuda::FindDriver(GetDevice()) != BackendKind::Cuda)
        GTEST_SKIP() << "Only CUDA can release shared memory without waiting";

    const Stream stream = GetStream();
    const Stream consumer(GetDriverDevice());
    const Array<int32_t> seen = Zeros<int32_t>({2}, consumer);
    std::optional<Array<int32_t>> dropped = Array<int32_t>({1, 2}, stream);
    stream.Synchronize();
    std::optional<cuda::MappedBuffer> mapped = cuda::MappedBuffer(dropped->GetBuffer());
    const Buffer shared =
        cuda::WrapBuffer(consumer.GetDevice(), mapped->GetPtr(), 2 * sizeof(int32_t), nullptr);
    {
        const BlockedStream blocked(consumer);
        seen.GetBuffer().CopyFrom(shared, 0, 0, shared.GetSize(), consumer);
        consumer.Flush();

        mapped.reset();
        dropped.reset();
        EXPECT_FALSE(consumer.IsComplete());

        for (int attempt = 0; attempt < 4; ++attempt)
            EXPECT_EQ(Full<int32_t>({2}, 9, stream).List(stream), (std::vector<int32_t>{9, 9}));
    }

    EXPECT_EQ(seen.List(consumer), (std::vector<int32_t>{1, 2}));
}

TEST_F(INTEROP_cuda, maps_new_memory_after_a_block_was_freed)
{
    constexpr size_t size_with_its_own_block = size_t{1} << 28;
    const Stream stream = GetStream();
    const Device driver = GetDriverDevice();

    for (const int32_t value : {3, 4})
    {
        const Buffer buffer(GetDevice(), size_with_its_own_block);
        buffer.Fill(0, sizeof(value), &value, sizeof(value), stream);
        stream.Synchronize();

        const cuda::MappedBuffer mapped(buffer);
        const Buffer seen = cuda::WrapBuffer(driver, mapped.GetPtr(), sizeof(value), nullptr);
        int32_t read = 0;
        driver.GetStream().CopyToHost(seen, 0, &read, sizeof(read));
        EXPECT_EQ(read, value);
    }
}

TEST_F(INTEROP_cuda, orders_a_cuda_stream_after_unfinished_work)
{
    const Device consumer_device = GetDriverDevice();
    const Stream consumer(consumer_device);
    const Stream producer = GetStream();
    const int32_t value_count = 1 << 22;
    const int32_t last_value = 40;
    const Buffer buffer(GetDevice(), value_count * sizeof(int32_t));
    const cuda::MappedBuffer mapped(buffer);
    const Buffer seen =
        cuda::WrapBuffer(consumer_device, mapped.GetPtr(), buffer.GetSize(), nullptr);
    std::vector<int32_t> values(value_count);

    for (int32_t value = 0; value <= last_value; ++value)
        buffer.Fill(0, buffer.GetSize(), &value, sizeof(value), producer);
    cuda::WaitForDevice(cuda::GetStreamHandle(consumer), GetDevice());
    consumer.CopyToHost(seen, 0, values.data(), seen.GetSize());

    EXPECT_EQ(values, std::vector<int32_t>(value_count, last_value));
}

TEST_F(INTEROP_cuda, refuses_streams_and_memory_on_other_backends)
{
    const Device& device = GetDevice();
    if (device.GetBackendKind() == BackendKind::Vulkan)
        EXPECT_THROW(cuda::GetStreamHandle(device.GetStream()), UnsupportedError);
    else
        EXPECT_THROW(vulkan::GetDeviceHandles(device), UnsupportedError);
}

TEST_F(INTEROP_cuda_native, runs_work_on_a_wrapped_stream)
{
    const Stream owner(GetDevice());
    const Stream wrapped = cuda::WrapStream(GetDevice(), cuda::GetStreamHandle(owner));

    EXPECT_EQ(cuda::GetStreamHandle(wrapped), cuda::GetStreamHandle(owner));
    EXPECT_EQ(Full<int32_t>({2}, 5, wrapped).List(wrapped), (std::vector<int32_t>{5, 5}));
}

TEST_F(INTEROP_cuda_native, keeps_a_wrapped_stream_alive_after_its_owner_goes)
{
    std::optional<Stream> owner(GetDevice());
    const Stream wrapped = cuda::WrapStream(GetDevice(), cuda::GetStreamHandle(*owner));

    owner.reset();

    EXPECT_EQ(Full<int32_t>({2}, 5, wrapped).List(wrapped), (std::vector<int32_t>{5, 5}));
}

TEST_F(INTEROP_cuda_native, writes_wrapped_memory_and_keeps_its_owner_until_the_buffer_goes)
{
    const Stream stream = GetStream();
    const Array<int32_t> memory = Zeros<int32_t>({2}, stream);
    auto owner = std::make_shared<int>(0);
    const std::weak_ptr<int> watched = owner;
    {
        const Buffer wrapped = cuda::WrapBuffer(
            GetDevice(), memory.GetBuffer().GetAddress(), 2 * sizeof(int32_t), std::move(owner)
        );
        const int32_t value = 9;
        wrapped.Fill(0, wrapped.GetSize(), &value, sizeof(value), stream);
        EXPECT_FALSE(watched.expired());
    }
    GetDevice().Synchronize();

    EXPECT_EQ(memory.List(stream), (std::vector<int32_t>{9, 9}));
    EXPECT_TRUE(watched.expired());
}

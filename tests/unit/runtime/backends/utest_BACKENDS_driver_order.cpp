// SPDX-License-Identifier: BSD-3-Clause

#include <chrono>
#include <cstdint>
#include <future>
#include <memory>
#include <optional>
#include <type_traits>
#include <vector>

#include <gtest/gtest.h>

#include "chrono_compute/runtime/array/Array.h"
#include "chrono_compute/runtime/backends/IDevice.h"
#include "chrono_compute/runtime/backends/cuda_hip/DriverOrder.h"
#include "chrono_compute/runtime/device/GpuSharing.h"
#include "chrono_compute/runtime/interop/Cuda.h"
#include "support/DeviceTest.h"

using namespace chrono_compute;

namespace {

class HeldDriverStream {
  public:
    HeldDriverStream(const DriverContext& context, void* stream)
        : m_released(m_release.get_future())
    {
        const auto wait = [](void* released) {
            static_cast<std::future<void>*>(released)->wait_for(std::chrono::seconds(5));
        };
        context.Call(context.GetApi().counters->launch_host_function, stream, +wait, &m_released);
    }

    void Release()
    {
        m_release.set_value();
    }

  private:
    std::promise<void> m_release;
    std::future<void> m_released;
};

}  // namespace

template <typename Order>
class BACKENDS_driver_order : public DeviceTest {
  protected:
    void SetUp() override
    {
        const Device& device = GetDevice();
        if (device.GetBackendKind() != BackendKind::Vulkan || !cuda::FindOrdinal(device))
            GTEST_SKIP() << "Needs a Vulkan device CUDA or HIP can use";

        m_context = GetGpuSharing(device).context;
        if (!m_context->GetApi().counters)
            GTEST_SKIP() << "Needs a driver with stream counters";
        if (std::is_same_v<Order, ImportedDriverOrder> && !m_context->GetApi().semaphores)
            GTEST_SKIP() << "Needs a driver that imports semaphores";
        m_order = std::make_unique<Order>(m_context, device.GetBackend());
        m_driver_stream = m_context->CreateStream(0);
    }

    void CopyOnDriver(const Array<int32_t>& source, const Array<int32_t>& target)
    {
        const cuda::MappedBuffer from(source.GetBuffer());
        const cuda::MappedBuffer to(target.GetBuffer());
        m_context->Call(
            m_context->GetApi().copy_memory,
            to.GetPtr(),
            from.GetPtr(),
            sizeof(int32_t),
            m_driver_stream.get()
        );
    }

    std::shared_ptr<const DriverContext> m_context;
    std::unique_ptr<IDriverOrder> m_order;
    std::shared_ptr<void> m_driver_stream;
};

using DriverOrders = ::testing::Types<ImportedDriverOrder, CountedDriverOrder>;
TYPED_TEST_SUITE(BACKENDS_driver_order, DriverOrders, );

TYPED_TEST(BACKENDS_driver_order, runs_driver_work_after_held_vulkan_work_without_blocking)
{
    const Stream producer(this->GetDevice());
    const Array<int32_t> source = Zeros<int32_t>({1}, producer);
    const Array<int32_t> seen = Zeros<int32_t>({1}, producer);
    producer.Synchronize();
    const std::shared_ptr<IFence> gate = this->GetDevice().GetBackend().CreateFence();

    producer.WaitFence({gate, 1});
    for (const int32_t value : {7, 8})
    {
        source.GetBuffer().Fill(0, sizeof(value), &value, sizeof(value), producer);
        this->m_order->MakeWait(this->m_driver_stream.get(), producer.MarkFence());
    }
    this->CopyOnDriver(source, seen);
    EXPECT_FALSE(producer.IsComplete());

    gate->Signal(1);
    this->m_context->Call(
        this->m_context->GetApi().synchronize_stream, this->m_driver_stream.get()
    );
    EXPECT_EQ(seen.List(producer), std::vector<int32_t>{8});
}

TYPED_TEST(BACKENDS_driver_order, runs_vulkan_work_after_held_driver_work_without_blocking)
{
    const Stream consumer(this->GetDevice());
    const Array<int32_t> source({5}, consumer);
    const Array<int32_t> copied = Zeros<int32_t>({1}, consumer);
    const Array<int32_t> seen = Zeros<int32_t>({1}, consumer);
    consumer.Synchronize();

    HeldDriverStream held(*this->m_context, this->m_driver_stream.get());
    this->CopyOnDriver(source, copied);
    const std::optional<FenceMark> mark = this->m_order->Signal(this->m_driver_stream.get());
    ASSERT_TRUE(mark);
    consumer.WaitFence(*mark);
    seen.GetBuffer().CopyFrom(copied.GetBuffer(), 0, 0, sizeof(int32_t), consumer);
    consumer.Flush();
    EXPECT_FALSE(consumer.IsComplete());

    held.Release();
    EXPECT_EQ(seen.List(consumer), std::vector<int32_t>{5});
}

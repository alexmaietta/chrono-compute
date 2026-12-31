// SPDX-License-Identifier: BSD-3-Clause

#include <cstdint>
#include <memory>
#include <vector>

#include <gtest/gtest.h>

#include "chrono_compute/runtime/array/AnyArray.h"
#include "chrono_compute/runtime/core/Error.h"
#include "chrono_compute/runtime/interop/Cpu.h"

using namespace chrono_compute;

TEST(INTEROP_cpu, runs_on_memory_it_doesnt_own_and_keeps_the_owner_alive)
{
    const Device device = GetDevice("cpu");
    auto owner = std::make_shared<std::vector<int32_t>>(4, 1);
    std::vector<int32_t>& values = *owner;
    const std::weak_ptr<const std::vector<int32_t>> watched = owner;

    {
        const Buffer buffer = cpu::WrapBuffer(device, values.data(), 16, owner);
        const int32_t five = 5;
        AnyArray(buffer, dtype_for<int32_t>, {4}).Fill(&five, device.GetStream());
        device.Synchronize();

        EXPECT_EQ(values, (std::vector<int32_t>{5, 5, 5, 5}));
        owner.reset();
        EXPECT_FALSE(watched.expired());
    }
    device.Synchronize();

    EXPECT_TRUE(watched.expired());
}

TEST(INTEROP_cpu, refuses_host_memory_on_other_devices)
{
    for (const Device& device : GetDevices())
    {
        if (device.GetBackendKind() == BackendKind::Cpu)
            continue;

        int32_t value = 0;
        EXPECT_THROW(cpu::WrapBuffer(device, &value, sizeof(value), nullptr), UnsupportedError);
    }
}

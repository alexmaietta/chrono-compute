// SPDX-License-Identifier: BSD-3-Clause

#pragma once

#include <cstdlib>
#include <optional>

#include <gtest/gtest.h>

#include "chrono_compute/runtime/device/Device.h"
#include "chrono_compute/runtime/device/Stream.h"
#include "support/ErrorLogFailure.h"

namespace chrono_compute {

class DeviceTest : public ::testing::Test {
  protected:
    static const Device& GetDevice()
    {
        if (!s_shared_device)
            s_shared_device = chrono_compute::GetDevice();
        return *s_shared_device;
    }

    static Stream GetStream()
    {
        return GetDevice().GetStream();
    }

  private:
    friend class SharedDeviceScope;

    static inline std::optional<Device> s_shared_device;
};

class ScopedDeviceConfig {
  public:
    ScopedDeviceConfig(const Device& device, const DeviceConfig& config)
        : m_device(device),
          m_previous(device.GetConfig())
    {
        m_device.SetConfig(config);
    }

    ~ScopedDeviceConfig()
    {
        m_device.SetConfig(m_previous);
    }

    ScopedDeviceConfig(const ScopedDeviceConfig&) = delete;
    ScopedDeviceConfig& operator=(const ScopedDeviceConfig&) = delete;

  private:
    Device m_device;
    DeviceConfig m_previous;
};

class HardwareTextureTest : public DeviceTest {
  protected:
    void SetUp() override
    {
        if (!GetDevice().SupportsHardwareTextures())
            GTEST_SKIP() << "Needs hardware textures";
    }
};

class SharedDeviceScope : public ::testing::Environment {
  public:
    void SetUp() override
    {
        if (const char* alias = std::getenv("CHRONO_COMPUTE_TEST_DEVICE"))
            SetDevice(chrono_compute::GetDevice(alias));
    }

    void TearDown() override
    {
        DeviceTest::s_shared_device.reset();
    }
};

inline ::testing::Environment* const shared_device_scope =
    ::testing::AddGlobalTestEnvironment(new SharedDeviceScope);

}  // namespace chrono_compute

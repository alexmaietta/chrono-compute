// SPDX-License-Identifier: BSD-3-Clause
#pragma once

#include <optional>
#include <string>
#include <vector>

#include <gtest/gtest.h>

#include "chrono_compute/device/adapter.h"
#include "chrono_compute/device/device.h"
#include "chrono_compute/device/runtime.h"
#include "chrono_compute/util/environment.h"

namespace chrono_compute::test {

inline constexpr const char* kTestBackendVariable = "CHRONO_COMPUTE_TEST_BACKEND";

inline std::vector<device::Backend> ListTestedBackends() {
    const std::vector<device::Backend> compiled = device::ListBackends();
    std::vector<util::Choice<device::Backend>> choices;
    choices.reserve(compiled.size());
    for (const device::Backend backend : compiled) {
        choices.push_back({device::BackendName(backend), backend});
    }

    const std::optional<device::Backend> chosen =
        util::ReadEnvironmentChoice(kTestBackendVariable, choices);
    return chosen ? std::vector<device::Backend>{*chosen} : compiled;
}

inline std::string NameBackend(const ::testing::TestParamInfo<device::Backend>& info) {
    return std::string(device::BackendName(info.param));
}

class BackendTest : public ::testing::TestWithParam<device::Backend> {
  protected:
    void SetUp() override {
        if (device::EnumerateAdapters(GetParam()).empty()) {
            GTEST_SKIP() << "no " << device::BackendName(GetParam()) << " adapter";
        }
    }

    device::Ref<device::Device> GetDevice() const {
        return device::Device::Get(GetParam());
    }

    device::Ref<device::Device> CreateDevice(device::DeviceDesc desc = {}) const {
        desc.backend = GetParam();
        return device::Device::Create(desc);
    }
};

class CurrentDeviceTest : public BackendTest {
  protected:
    void SetUp() override {
        BackendTest::SetUp();
        if (IsSkipped()) {
            return;
        }

        m_device = GetDevice();
        m_scope.emplace(m_device);
    }

    device::Ref<device::Device> m_device;
    std::optional<device::ScopedDevice> m_scope;
};

} // namespace chrono_compute::test

#define CHRONO_COMPUTE_INSTANTIATE_BACKEND_TESTS(suite)                                            \
    GTEST_ALLOW_UNINSTANTIATED_PARAMETERIZED_TEST(suite);                                          \
    INSTANTIATE_TEST_SUITE_P(, suite,                                                              \
                             ::testing::ValuesIn(::chrono_compute::test::ListTestedBackends()),    \
                             ::chrono_compute::test::NameBackend)

#define CHRONO_COMPUTE_SKIP_WITHOUT_FEATURE(holder, feature)                                       \
    do {                                                                                           \
        if (!(holder).Has(feature)) {                                                              \
            GTEST_SKIP() << "no " << ::chrono_compute::device::FeatureName(feature);               \
        }                                                                                          \
    } while (false)

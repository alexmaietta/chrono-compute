// SPDX-License-Identifier: BSD-3-Clause
#pragma once

#include <algorithm>
#include <optional>
#include <string>
#include <string_view>
#include <vector>

#include <gtest/gtest.h>

#include "chrono_compute/device/adapter.h"
#include "chrono_compute/device/device.h"
#include "chrono_compute/device/runtime.h"
#include "chrono_compute/util/environment.h"
#include "chrono_compute/util/text.h"

namespace chrono_compute::test {

inline constexpr const char* kTestBackendVariable = "CHRONO_COMPUTE_TEST_BACKEND";

inline std::vector<device::Backend> ListTestedBackends() {
    const std::vector<device::Backend> compiled = device::ListBackends();
    const std::string chosen = util::Lowercase(util::ReadEnvironmentVariable(kTestBackendVariable));
    if (chosen.empty()) {
        return compiled;
    }

    std::vector<std::string> names;
    names.reserve(compiled.size());
    for (const device::Backend backend : compiled) {
        names.emplace_back(device::BackendName(backend));
    }
    std::vector<device::Backend> tested;
    for (const std::string_view name : util::Split(chosen, ',')) {
        const auto found = std::find(names.begin(), names.end(), name);
        if (found == names.end()) {
            util::ThrowUnknownChoice(kTestBackendVariable, name, names);
        }
        tested.push_back(compiled[size_t(found - names.begin())]);
    }
    return tested;
}

inline std::string NameBackend(const ::testing::TestParamInfo<device::Backend>& info) {
    return std::string(device::BackendName(info.param));
}

inline bool IsBackendTested(device::Backend backend) {
    const std::vector<device::Backend> tested = ListTestedBackends();
    return std::find(tested.begin(), tested.end(), backend) != tested.end();
}

inline bool IsBackendChosen() {
    return !util::ReadEnvironmentVariable(kTestBackendVariable).empty();
}

} // namespace chrono_compute::test

#define CHRONO_COMPUTE_SKIP_WITHOUT_BACKEND(backend)                                               \
    do {                                                                                           \
        const std::string_view chronoComputeName = ::chrono_compute::device::BackendName(backend); \
        if (!::chrono_compute::test::IsBackendTested(backend)) {                                   \
            GTEST_SKIP() << chronoComputeName << " isn't among the tested backends";               \
        }                                                                                          \
        if (::chrono_compute::device::EnumerateAdapters(backend).empty()) {                        \
            if (::chrono_compute::test::IsBackendChosen()) {                                       \
                GTEST_FAIL() << ::chrono_compute::test::kTestBackendVariable << " names "          \
                             << chronoComputeName << ", which has no adapter";                     \
            }                                                                                      \
            GTEST_SKIP() << "no " << chronoComputeName << " adapter";                              \
        }                                                                                          \
    } while (false)

namespace chrono_compute::test {

class BackendTest : public ::testing::TestWithParam<device::Backend> {
  protected:
    void SetUp() override {
        CHRONO_COMPUTE_SKIP_WITHOUT_BACKEND(GetParam());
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
        if (IsSkipped() || HasFailure()) {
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

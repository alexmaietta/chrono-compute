// SPDX-License-Identifier: BSD-3-Clause

#include <gtest/gtest.h>

#include "chrono_compute/runtime/backends/vulkan/VulkanRequirements.h"

using namespace chrono_compute;

namespace {

bool DropsInLlvmpipe(uint32_t major, uint32_t minor, uint32_t patch)
{
    return DropsVisibleInstances(
        VK_DRIVER_ID_MESA_LLVMPIPE, VK_MAKE_API_VERSION(0, major, minor, patch)
    );
}

}  // namespace

TEST(BACKENDS_vulkan_requirements, knows_the_llvmpipe_versions_that_drop_visible_instances)
{
    EXPECT_FALSE(DropsInLlvmpipe(25, 0, 7));
    EXPECT_TRUE(DropsInLlvmpipe(25, 1, 0));
    EXPECT_TRUE(DropsInLlvmpipe(26, 2, 7));
    EXPECT_FALSE(DropsInLlvmpipe(26, 2, 8));
    EXPECT_TRUE(DropsInLlvmpipe(26, 3, 0));
    EXPECT_TRUE(DropsInLlvmpipe(26, 3, 1));
    EXPECT_FALSE(DropsInLlvmpipe(26, 3, 2));
}

TEST(BACKENDS_vulkan_requirements, trusts_instances_of_other_mesa_drivers)
{
    constexpr uint32_t broken_in_llvmpipe = VK_MAKE_API_VERSION(0, 26, 0, 8);

    EXPECT_FALSE(DropsVisibleInstances(VK_DRIVER_ID_INTEL_OPEN_SOURCE_MESA, broken_in_llvmpipe));
}

// SPDX-License-Identifier: BSD-3-Clause

#include <string>

#include <gtest/gtest.h>

#include "chrono_compute/runtime/core/BuildInfo.h"

using namespace chrono_compute;

TEST(CORE_build_info, reports_the_version_in_the_version_file)
{
    const BuildInfo& build_info = GetBuildInfo();

    EXPECT_EQ(build_info.full_version, EXPECTED_VERSION);
    EXPECT_EQ(std::string(build_info.full_version).rfind(build_info.version.ToString(), 0), 0u);
}

TEST(CORE_build_info, records_a_commit_and_a_build_date)
{
    const BuildInfo& build_info = GetBuildInfo();

    EXPECT_FALSE(build_info.commit.empty());
    EXPECT_FALSE(build_info.build_date.empty());
}

TEST(CORE_build_info, compares_versions_by_every_component)
{
    EXPECT_EQ((Version{1, 2, 3}), (Version{1, 2, 3}));
    EXPECT_NE((Version{1, 2, 3}), (Version{1, 2, 4}));
    EXPECT_EQ((Version{1, 2, 3}).ToString(), "1.2.3");
}

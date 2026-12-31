// SPDX-License-Identifier: BSD-3-Clause

#include <filesystem>
#include <fstream>

#include <gtest/gtest.h>

#include "chrono_compute/runtime/core/TemporaryFolder.h"

using namespace chrono_compute;

TEST(CORE_temporary_folder, gives_each_owner_its_own_folder)
{
    const TemporaryFolder first;
    const TemporaryFolder second;

    EXPECT_TRUE(std::filesystem::is_directory(first.GetPath()));
    EXPECT_TRUE(std::filesystem::is_directory(second.GetPath()));
    EXPECT_NE(first.GetPath(), second.GetPath());
}

TEST(CORE_temporary_folder, removes_the_folder_with_its_files)
{
    std::filesystem::path path;
    {
        const TemporaryFolder folder;
        path = folder.GetPath();
        std::filesystem::create_directory(path / "nested");
        std::ofstream(path / "nested" / "file.txt") << "text";
    }

    EXPECT_FALSE(std::filesystem::exists(path));
}

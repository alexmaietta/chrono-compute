// SPDX-License-Identifier: BSD-3-Clause

#include <filesystem>
#include <fstream>

#include <gtest/gtest.h>

#include "chrono_compute/runtime/core/File.h"

using namespace chrono_compute;

TEST(CORE_file, finds_a_free_file_by_numbering_the_name)
{
    const std::filesystem::path directory =
        std::filesystem::path(::testing::TempDir()) / "cc_free_file";
    std::filesystem::remove_all(directory);
    std::filesystem::create_directories(directory);
    const std::filesystem::path wanted = directory / "movie.mp4";

    EXPECT_EQ(FindFreeFile(wanted), wanted);
    std::ofstream(wanted).put('a');
    EXPECT_EQ(FindFreeFile(wanted), directory / "movie_2.mp4");
    std::ofstream(directory / "movie_2.mp4").put('a');
    EXPECT_EQ(FindFreeFile(wanted), directory / "movie_3.mp4");

    std::filesystem::remove_all(directory);
}

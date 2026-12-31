// SPDX-License-Identifier: BSD-3-Clause

#include <atomic>
#include <chrono>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <limits>
#include <optional>
#include <string>
#include <thread>
#include <vector>

#include <gtest/gtest.h>

#include "chrono_compute/runtime/core/BuildInfo.h"
#include "chrono_compute/runtime/core/DiskCache.h"
#include "chrono_compute/runtime/core/Error.h"

using namespace chrono_compute;
using namespace std::string_literals;

namespace {

constexpr uint64_t unlimited = std::numeric_limits<uint64_t>::max();

class CORE_disk_cache : public ::testing::Test {
  protected:
    void SetUp() override
    {
        const ::testing::TestInfo& test = *::testing::UnitTest::GetInstance()->current_test_info();
        m_directory = std::filesystem::path(::testing::TempDir()) /
                      (std::string("chrono_compute_") + test.test_suite_name() + "_" + test.name());
        std::filesystem::remove_all(m_directory);
    }

    void TearDown() override
    {
        std::filesystem::remove_all(m_directory);
    }

    void SetLastUse(const CacheEntry& entry, std::chrono::hours age) const
    {
        std::filesystem::last_write_time(
            m_directory / entry.GetFolderName(), std::filesystem::file_time_type::clock::now() - age
        );
    }

    std::filesystem::path m_directory;
    CacheEntry m_entry{"__main__", 0x930e08f1234567ab};
};

}  // namespace

TEST_F(CORE_disk_cache, places_entries_in_an_absolute_folder_for_this_version)
{
    const std::filesystem::path directory = GetCacheDirectory();

    EXPECT_TRUE(directory.is_absolute());
    EXPECT_EQ(directory.filename().u8string(), GetBuildInfo().full_version);
}

TEST_F(CORE_disk_cache, names_folders_after_the_entry_and_its_short_hash)
{
    const CacheEntry unsafe{"a/b c", 0};

    EXPECT_EQ(m_entry.GetFolderName(), "cc___main___930e08f");
    EXPECT_EQ(unsafe.GetFolderName(), "cc_a_b_c_0000000");
}

TEST_F(CORE_disk_cache, loads_the_files_it_stored)
{
    const DiskCache cache(m_directory, unlimited);
    const std::string binary = "cached\0bytes"s;

    cache.Store(m_entry, {{".spv", binary}, {".meta", "meta"}});

    EXPECT_EQ(cache.Load(m_entry, ".spv"), binary);
    EXPECT_EQ(cache.Load(m_entry, ".meta"), "meta");
    EXPECT_TRUE(
        std::filesystem::is_regular_file(
            m_directory / "cc___main___930e08f" / "cc___main___930e08f.spv"
        )
    );
}

TEST_F(CORE_disk_cache, stores_entries_whose_paths_pass_the_limit_of_windows)
{
    constexpr size_t long_name_length = 200;
    const DiskCache cache(m_directory, unlimited);
    const CacheEntry entry{std::string(long_name_length, 'k'), m_entry.key};

    cache.Store(entry, {{".meta", "meta"}});

    EXPECT_EQ(cache.Load(entry, ".meta"), "meta");
    cache.Clear();
    EXPECT_EQ(cache.Load(entry, ".meta"), std::nullopt);
}

TEST_F(CORE_disk_cache, misses_an_entry_it_never_stored)
{
    const DiskCache cache(m_directory, unlimited);
    cache.Store(m_entry, {{".meta", "meta"}});

    EXPECT_EQ(cache.Load({"other", m_entry.key}, ".meta"), std::nullopt);
}

TEST_F(CORE_disk_cache, replaces_every_file_of_an_entry_stored_twice)
{
    const DiskCache cache(m_directory, unlimited);
    cache.Store(m_entry, {{".spv", "first"}, {".meta", "first"}});

    cache.Store(m_entry, {{".meta", "second"}});

    EXPECT_EQ(cache.Load(m_entry, ".meta"), "second");
    EXPECT_EQ(cache.Load(m_entry, ".spv"), std::nullopt);
}

TEST_F(CORE_disk_cache, takes_the_same_entry_from_several_writers_at_once)
{
    constexpr int writer_count = 8;
    constexpr int store_count = 100;
    const DiskCache cache(m_directory, unlimited);
    std::atomic<int> failure_count = 0;

    std::vector<std::thread> writers;
    for (int writer = 0; writer < writer_count; ++writer)
        writers.emplace_back([&] {
            for (int store = 0; store < store_count; ++store)
            {
                try
                {
                    cache.Store(m_entry, {{".spv", "code"}, {".meta", "meta"}});
                }
                catch (const Error&)
                {
                    ++failure_count;
                }
            }
        });
    for (std::thread& writer : writers)
        writer.join();

    EXPECT_EQ(failure_count, 0);
    EXPECT_EQ(cache.Load(m_entry, ".spv"), "code");
    EXPECT_EQ(cache.Load(m_entry, ".meta"), "meta");
}

TEST_F(CORE_disk_cache, clears_only_its_entry_folders)
{
    const DiskCache cache(m_directory, unlimited);
    cache.Store(m_entry, {{".meta", "meta"}});
    std::filesystem::create_directories(m_directory / "keep");
    std::filesystem::create_directories(m_directory / "partial_cc___main___930e08f_1");

    cache.Clear();

    EXPECT_EQ(cache.Load(m_entry, ".meta"), std::nullopt);
    EXPECT_FALSE(std::filesystem::exists(m_directory / "partial_cc___main___930e08f_1"));
    EXPECT_TRUE(std::filesystem::exists(m_directory / "keep"));
}

TEST_F(CORE_disk_cache, evicts_the_least_recently_used_entries_beyond_its_size_limit)
{
    const DiskCache cache(m_directory, std::string("used").size() * 2);
    const CacheEntry first{"first", 1};
    const CacheEntry second{"second", 2};
    const CacheEntry third{"third", 3};
    cache.Store(first, {{".meta", "used"}});
    cache.Store(second, {{".meta", "used"}});
    SetLastUse(first, std::chrono::hours(2));
    SetLastUse(second, std::chrono::hours(1));
    cache.MarkUsed(first);

    cache.Store(third, {{".meta", "used"}});

    EXPECT_EQ(cache.Load(first, ".meta"), "used");
    EXPECT_EQ(cache.Load(second, ".meta"), std::nullopt);
    EXPECT_EQ(cache.Load(third, ".meta"), "used");
}

TEST_F(CORE_disk_cache, keeps_the_entry_it_stored_even_beyond_its_size_limit)
{
    const DiskCache cache(m_directory, 0);

    cache.Store(m_entry, {{".meta", "meta"}});

    EXPECT_EQ(cache.Load(m_entry, ".meta"), "meta");
}

TEST_F(CORE_disk_cache, reports_a_directory_it_cannot_write)
{
    std::filesystem::create_directories(m_directory);
    const std::filesystem::path file = m_directory / "file";
    std::ofstream(file) << "not a directory";
    const DiskCache cache(file / "cache", unlimited);

    EXPECT_THROW(cache.Store(m_entry, {{".meta", "meta"}}), Error);
}

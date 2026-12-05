// SPDX-License-Identifier: BSD-3-Clause
#include <chrono>
#include <filesystem>
#include <fstream>
#include <optional>
#include <string>
#include <thread>
#include <vector>

#include <gtest/gtest.h>

#include "chrono_compute/util/disk_cache.h"
#include "support/support.h"

namespace chrono_compute::util {
namespace {

namespace fs = std::filesystem;

std::vector<fs::path> ListFiles(const fs::path& directory) {
    std::vector<fs::path> files;
    for (const fs::directory_entry& entry : fs::recursive_directory_iterator(directory)) {
        if (entry.is_regular_file()) {
            files.push_back(entry.path());
        }
    }
    return files;
}

class DiskCacheTest : public ::testing::Test {
  protected:
    const test::TemporaryDirectory m_directory{"chrono_compute_disk_cache"};
    const fs::path m_root = m_directory.Path() / "root";
};

TEST_F(DiskCacheTest, StoresAndLoadsBinaryEntries) {
    const DiskCache cache(m_root / "writable");
    const std::string bytes("\x00\x01\xff binary\n", 11);
    EXPECT_FALSE(cache.Load("kernel a"));

    cache.Store("kernel a", bytes);
    EXPECT_EQ(cache.Load("kernel a"), bytes);

    cache.Store("kernel a", "replaced");
    EXPECT_EQ(cache.Load("kernel a"), "replaced");
    EXPECT_FALSE(cache.Load("kernel b"));
    EXPECT_EQ(ListFiles(m_root).size(), 1u);
}

TEST_F(DiskCacheTest, FallsBackToShippedDirectoriesInOrder) {
    DiskCache(m_root / "first").Store("shared", "first");
    DiskCache(m_root / "second").Store("shared", "second");
    DiskCache(m_root / "second").Store("only second", "deep");
    const DiskCache cache(m_root / "writable", {m_root / "first", m_root / "second"});

    EXPECT_EQ(cache.Load("shared"), "first");
    EXPECT_EQ(cache.Load("only second"), "deep");

    cache.Store("shared", "mine");
    EXPECT_EQ(cache.Load("shared"), "mine");
}

TEST_F(DiskCacheTest, RejectsEntriesWithTheWrongPreamble) {
    const DiskCache cache(m_root);
    cache.Store("key", "value");
    const std::vector<fs::path> files = ListFiles(m_root);
    ASSERT_EQ(files.size(), 1u);

    std::ofstream(files[0], std::ios::binary | std::ios::trunc) << "not a cache entry";

    EXPECT_FALSE(cache.Load("key"));
}

TEST_F(DiskCacheTest, MarksEntriesAsUsedWhenLoaded) {
    const DiskCache cache(m_root);
    cache.Store("key", "value");
    const fs::path entry = ListFiles(m_root).at(0);
    const fs::file_time_type stale = fs::file_time_type::clock::now() - std::chrono::hours(2);
    fs::last_write_time(entry, stale);

    ASSERT_TRUE(cache.Load("key"));

    EXPECT_GT(fs::last_write_time(entry), stale + std::chrono::hours(1));
}

TEST_F(DiskCacheTest, ConcurrentStoresLeaveOneCompleteEntry) {
    const DiskCache cache(m_root);
    constexpr int kWriters = 8;
    constexpr int kStores = 25;
    constexpr size_t kEntryBytes = 4096;
    std::vector<std::thread> threads;
    threads.reserve(kWriters);
    for (int t = 0; t < kWriters; ++t) {
        threads.emplace_back([&cache, t] {
            for (int i = 0; i < kStores; ++i) {
                cache.Store("contended", std::string(kEntryBytes, char('a' + t)));
            }
        });
    }
    for (std::thread& thread : threads) {
        thread.join();
    }

    const std::string loaded = cache.Load("contended").value_or(std::string());
    ASSERT_EQ(loaded.size(), kEntryBytes);
    EXPECT_EQ(loaded.find_first_not_of(loaded.front()), std::string::npos);
    EXPECT_EQ(ListFiles(m_root).size(), 1u);
}

TEST(UserCacheDirectoryTest, HonorsTheOverride) {
    const test::ScopedEnvironment chosen("CHRONO_COMPUTE_CACHE_DIR", "chosen_cache");

    EXPECT_EQ(UserCacheDirectory(), fs::path("chosen_cache"));
}

TEST(UserCacheDirectoryTest, DefaultsToAPerUserDirectory) {
    const test::ScopedEnvironment unset("CHRONO_COMPUTE_CACHE_DIR", std::nullopt);

    EXPECT_FALSE(UserCacheDirectory().empty());
}

} // namespace
} // namespace chrono_compute::util

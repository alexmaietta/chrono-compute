// SPDX-License-Identifier: BSD-3-Clause

#pragma once

#include <cstdint>
#include <filesystem>
#include <random>
#include <string>
#include <vector>

#include <gtest/gtest.h>

#include "chrono_compute/runtime/core/KernelCache.h"

namespace chrono_compute {

class TemporaryKernelCache {
  public:
    TemporaryKernelCache()
        : m_previous(GetKernelCacheDirectory()),
          m_previous_size_limit(GetKernelCacheSizeLimit()),
          m_directory(MakeDirectoryName())
    {
        std::filesystem::remove_all(m_directory);
        SetKernelCacheDirectory(m_directory);
    }

    ~TemporaryKernelCache()
    {
        SetKernelCacheDirectory(m_previous);
        SetKernelCacheSizeLimit(m_previous_size_limit);
        std::filesystem::remove_all(m_directory);
    }

    TemporaryKernelCache(const TemporaryKernelCache&) = delete;
    TemporaryKernelCache& operator=(const TemporaryKernelCache&) = delete;

    std::vector<std::filesystem::path> ListEntries() const
    {
        std::vector<std::filesystem::path> entries;
        if (!std::filesystem::exists(m_directory))
            return entries;
        for (const auto& entry : std::filesystem::directory_iterator(m_directory))
            entries.push_back(entry.path());
        return entries;
    }

  private:
    static std::filesystem::path MakeDirectoryName()
    {
        const ::testing::TestInfo& test = *::testing::UnitTest::GetInstance()->current_test_info();
        return std::filesystem::path(::testing::TempDir()) /
               (std::string("chrono_compute_") + test.test_suite_name() + "_" + test.name() + "_" +
                std::to_string(std::random_device{}()));
    }

    std::filesystem::path m_previous;
    uint64_t m_previous_size_limit;
    std::filesystem::path m_directory;
};

}  // namespace chrono_compute

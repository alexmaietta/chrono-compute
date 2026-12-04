// SPDX-License-Identifier: BSD-3-Clause
#pragma once

#include <filesystem>
#include <optional>
#include <string>
#include <string_view>
#include <vector>

#include "chrono_compute/util_export.h"

namespace chrono_compute::util {

class CHRONO_COMPUTE_UTIL_API DiskCache {
  public:
    explicit DiskCache(std::filesystem::path directory,
                       std::vector<std::filesystem::path> shippedDirectories = {});

    std::optional<std::string> Load(std::string_view key) const;

    void Store(std::string_view key, std::string_view bytes) const;

  private:
    std::filesystem::path EntryPath(std::string_view key) const;

    std::filesystem::path m_directory;
    std::vector<std::filesystem::path> m_shippedDirectories;
};

CHRONO_COMPUTE_UTIL_API std::filesystem::path UserCacheDirectory();

} // namespace chrono_compute::util

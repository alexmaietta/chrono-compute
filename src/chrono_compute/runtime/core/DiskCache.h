// SPDX-License-Identifier: BSD-3-Clause

#pragma once

#include <cstdint>
#include <filesystem>
#include <map>
#include <optional>
#include <string>

namespace chrono_compute {

std::filesystem::path GetCacheDirectory();

struct CacheEntry {
    std::string name;
    uint64_t key;

    std::string GetShortHash() const;
    std::string GetFolderName() const;
};

class DiskCache {
  public:
    DiskCache(const std::filesystem::path& directory, uint64_t size_limit);

    std::optional<std::string> Load(const CacheEntry& entry, const std::string& extension) const;
    void MarkUsed(const CacheEntry& entry) const;
    void Store(const CacheEntry& entry, const std::map<std::string, std::string>& files) const;
    void Clear() const;

  private:
    void Trim(const std::string& kept_folder) const;

    std::filesystem::path m_directory;
    uint64_t m_size_limit;
};

}  // namespace chrono_compute

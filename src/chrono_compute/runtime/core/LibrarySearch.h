// SPDX-License-Identifier: BSD-3-Clause

#pragma once

#include <filesystem>
#include <initializer_list>
#include <regex>
#include <string>
#include <vector>

#include "chrono_compute/runtime/core/Library.h"

namespace chrono_compute {

class LibrarySearch {
  public:
    explicit LibrarySearch(const std::string& name);

    void AddOverride(const char* variable);
    void AddLoaded();
    void AddBesideLoaded(const std::string& name);
    void AddWheel(const std::filesystem::path& package);
    void AddRoot(const char* variable);
    void AddSystem(std::initializer_list<int> versions);
    void AddDirectory(const std::filesystem::path& directory);

    Library Open() const;

  private:
    void AddCandidate(const std::filesystem::path& file);
    void AddMiss(const std::string& reason);
    void AddInstallation(const std::filesystem::path& root);
    std::vector<std::filesystem::path> FindFiles(const std::filesystem::path& directory) const;

    std::string m_name;
    std::regex m_file_pattern;
    std::vector<std::filesystem::path> m_candidates;
    std::vector<std::string> m_misses;
    bool m_is_overridden = false;
};

}  // namespace chrono_compute

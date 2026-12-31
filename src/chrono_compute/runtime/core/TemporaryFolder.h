// SPDX-License-Identifier: BSD-3-Clause

#pragma once

#include <filesystem>

namespace chrono_compute {

class TemporaryFolder {
  public:
    TemporaryFolder();
    ~TemporaryFolder();

    TemporaryFolder(const TemporaryFolder&) = delete;
    TemporaryFolder& operator=(const TemporaryFolder&) = delete;

    const std::filesystem::path& GetPath() const;

  private:
    std::filesystem::path m_path;
};

}  // namespace chrono_compute

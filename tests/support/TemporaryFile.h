// SPDX-License-Identifier: BSD-3-Clause

#pragma once

#include <filesystem>
#include <random>
#include <string>
#include <system_error>

#include <gtest/gtest.h>

namespace chrono_compute {

class TemporaryFile {
  public:
    explicit TemporaryFile(const std::string& extension)
        : m_path(
              std::filesystem::path(::testing::TempDir()) /
              ("chrono_compute_" + std::to_string(std::random_device{}()) + extension)
          )
    {
    }

    ~TemporaryFile()
    {
        std::error_code error;
        std::filesystem::remove(m_path, error);
    }

    TemporaryFile(const TemporaryFile&) = delete;
    TemporaryFile& operator=(const TemporaryFile&) = delete;

    const std::filesystem::path& GetPath() const
    {
        return m_path;
    }

  private:
    std::filesystem::path m_path;
};

}  // namespace chrono_compute

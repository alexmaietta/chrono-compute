// SPDX-License-Identifier: BSD-3-Clause

#pragma once

#include <filesystem>
#include <vector>

namespace chrono_compute {

class Library {
  public:
    explicit Library(const std::filesystem::path& path);
    ~Library();

    Library(const Library&) = delete;
    Library& operator=(const Library&) = delete;

    bool HasSymbol(const char* name) const;
    void* GetSymbol(const char* name) const;

    template <typename Function>
    Function* GetFunction(const char* name) const
    {
        return reinterpret_cast<Function*>(GetSymbol(name));
    }

  private:
    std::filesystem::path m_path;
    void* m_handle = nullptr;
};

std::vector<std::filesystem::path> ListLoadedLibraries();
std::filesystem::path FindOwnLibrary();

}  // namespace chrono_compute

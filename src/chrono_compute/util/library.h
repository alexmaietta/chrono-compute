// SPDX-License-Identifier: BSD-3-Clause
#pragma once

#include <filesystem>
#include <optional>
#include <string>
#include <string_view>
#include <utility>
#include <variant>
#include <vector>

#include "chrono_compute/util/error.h"
#include "chrono_compute/util/log.h"
#include "chrono_compute/util_export.h"

namespace chrono_compute::util {

class CHRONO_COMPUTE_UTIL_API Library {
  public:
    Library() = default;

    static Library Load(const std::vector<std::string>& names,
                        const std::vector<std::string>& fallbackDirectories = {});

    static Library FindLoaded(const std::vector<std::string>& names);

    static Library Open(const std::filesystem::path& file);

    explicit operator bool() const {
        return m_handle != nullptr;
    }

    const std::string& Name() const {
        return m_name;
    }

    void* FindSymbol(const char* name) const;

    template <class Function> Function FindSymbol(const char* name) const {
        return reinterpret_cast<Function>(FindSymbol(name));
    }

  private:
    Library(void* handle, std::string name);

    static Library FirstLoaded(const std::vector<std::string>& names);

    static Library FirstOpened(const std::vector<std::string>& files);

    void* m_handle = nullptr;
    std::string m_name;
};

class SymbolResolver {
  public:
    explicit SymbolResolver(Library library) : m_library(std::move(library)) {}

    template <class Function> void operator()(const char* name, Function& function) {
        function = m_library.FindSymbol<Function>(name);
        if (function == nullptr && !m_firstMissing) {
            m_firstMissing = name;
        }
    }

    const std::optional<std::string>& FirstMissing() const {
        return m_firstMissing;
    }

  private:
    Library m_library;
    std::optional<std::string> m_firstMissing;
};

template <class Api> using Loaded = std::variant<Api, std::string>;

template <class Api> Loaded<Api> LogIfUnavailable(std::string_view name, Loaded<Api> loaded) {
    if (const std::string* reason = std::get_if<std::string>(&loaded)) {
        Log(LogLevel::Debug, std::string(name) + " can't be used here: " + *reason);
    }
    return loaded;
}

template <class Api> const Api& RequireLoaded(const Loaded<Api>& loaded) {
    if (const Api* api = std::get_if<Api>(&loaded)) {
        return *api;
    }
    throw UnsupportedError(std::get<std::string>(loaded));
}

struct CHRONO_COMPUTE_UTIL_API SoleCopy {
    explicit SoleCopy(std::string_view layer, const void* anchor = nullptr);
};

} // namespace chrono_compute::util

// SPDX-License-Identifier: BSD-3-Clause
#include "chrono_compute/util/library.h"

#include <algorithm>
#include <cctype>
#include <charconv>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <system_error>
#include <utility>

#ifdef _WIN32
#include <windows.h>
#else
#include <dlfcn.h>
#endif

#include <fmt/format.h>

#include "chrono_compute/util/environment.h"
#include "chrono_compute/util/text.h"
#include "chrono_compute/util/version.h"

namespace chrono_compute::util {
namespace {

constexpr const char* kLibraryPathVariable = "CHRONO_COMPUTE_LIBRARY_PATH";
#ifdef _WIN32
constexpr char kPathSeparator = ';';
#else
constexpr char kPathSeparator = ':';
#endif
constexpr std::string_view kSharedObjectSuffix = ".so";

void* FindLoadedHandle(const std::string& name) {
#ifdef _WIN32
    return GetModuleHandleA(name.c_str());
#else
    return dlopen(name.c_str(), RTLD_NOW | RTLD_LOCAL | RTLD_NOLOAD);
#endif
}

void* OpenHandle(const std::filesystem::path& file) {
#ifdef _WIN32
    return LoadLibraryW(file.c_str());
#else
    return dlopen(file.c_str(), RTLD_NOW | RTLD_LOCAL);
#endif
}

std::string DescribeLastLoadError() {
#ifdef _WIN32
    return std::system_category().message(int(GetLastError()));
#else
    const char* reason = dlerror(); // NOLINT(concurrency-mt-unsafe)
    return reason != nullptr ? reason : "unknown reason";
#endif
}

std::vector<std::string> AddUnversionedNames(const std::vector<std::string>& names) {
    std::vector<std::string> all = names;
    for (const std::string_view name : names) {
        const size_t suffix = name.find(".so.");
        if (suffix == std::string_view::npos) {
            continue;
        }

        const std::string unversioned(name.substr(0, suffix + kSharedObjectSuffix.size()));
        if (std::find(all.begin(), all.end(), unversioned) == all.end()) {
            all.push_back(unversioned);
        }
    }
    return all;
}

std::vector<std::string> FilesInDirectories(const std::vector<std::string_view>& directories,
                                            const std::vector<std::string>& names) {
    std::vector<std::string> files;
    for (const std::string_view directory : directories) {
        if (directory.empty()) {
            continue;
        }
        for (const std::string& name : names) {
            files.push_back((std::filesystem::path(directory) / name).string());
        }
    }
    return files;
}

} // namespace

Library Library::Load(const std::vector<std::string>& names,
                      const std::vector<std::string>& fallbackDirectories) {
    const std::vector<std::string> candidates = AddUnversionedNames(names);
    if (Library loaded = FirstLoaded(candidates)) {
        Log(LogLevel::Debug, fmt::format("using the {} already in the process", loaded.Name()));
        return loaded;
    }

    const std::string searchPath = ReadEnvironmentVariable(kLibraryPathVariable);
    const std::vector<std::string_view> fallbacks(fallbackDirectories.begin(),
                                                  fallbackDirectories.end());

    Library library =
        FirstOpened(FilesInDirectories(Split(searchPath, kPathSeparator), candidates));
    if (!library) {
        library = FirstOpened(names);
    }
    if (!library) {
        library = FirstOpened(FilesInDirectories(fallbacks, candidates));
    }

    if (library) {
        Log(LogLevel::Debug, fmt::format("loaded {}", library.Name()));
    }
    return library;
}

Library Library::FindLoaded(const std::vector<std::string>& names) {
    return FirstLoaded(AddUnversionedNames(names));
}

Library Library::Open(const std::filesystem::path& file) {
    const std::filesystem::path absolute = std::filesystem::absolute(file);
    void* handle = OpenHandle(absolute);
    if (handle == nullptr) {
        throw Error(fmt::format("can't load {}: {}", absolute.string(), DescribeLastLoadError()));
    }
    return Library(handle, absolute.string());
}

void* Library::FindSymbol(const char* name) const {
    if (m_handle == nullptr) {
        return nullptr;
    }
#ifdef _WIN32
    return reinterpret_cast<void*>(GetProcAddress(static_cast<HMODULE>(m_handle), name));
#else
    return dlsym(m_handle, name);
#endif
}

Library::Library(void* handle, std::string name) : m_handle(handle), m_name(std::move(name)) {}

Library Library::FirstLoaded(const std::vector<std::string>& names) {
    for (const std::string& name : names) {
        if (void* handle = FindLoadedHandle(name)) {
            return Library(handle, name);
        }
    }
    return Library();
}

Library Library::FirstOpened(const std::vector<std::string>& files) {
    for (const std::string& file : files) {
        if (void* handle = OpenHandle(file)) {
            return Library(handle, file);
        }
    }
    return Library();
}

namespace {

struct Claim {
    std::string_view module;
    std::string_view version;
    uintptr_t address = 0;
};

std::optional<Claim> ParseClaim(std::string_view text) {
    const auto [described, address] = SplitLast(text, '|');
    const auto [module, version] = SplitLast(described, '|');

    Claim claim{module, version};
    const auto [end, error] =
        std::from_chars(address.data(), address.data() + address.size(), claim.address, 16);
    if (module.empty() || error != std::errc()) {
        return std::nullopt;
    }
    return claim;
}

std::filesystem::path FindModuleFile(const void* address) {
#ifdef _WIN32
    HMODULE handle = nullptr;
    const DWORD flags =
        GET_MODULE_HANDLE_EX_FLAG_FROM_ADDRESS | GET_MODULE_HANDLE_EX_FLAG_UNCHANGED_REFCOUNT;
    if (!GetModuleHandleExW(flags, static_cast<LPCWSTR>(address), &handle)) {
        return {};
    }

    wchar_t path[MAX_PATH] = {};
    const DWORD length = GetModuleFileNameW(handle, path, MAX_PATH);
    const bool truncated = length == MAX_PATH;
    if (length == 0 || truncated) {
        return {};
    }
    return path;
#else
    Dl_info info{};
    if (dladdr(address, &info) == 0 || info.dli_fname == nullptr) {
        return {};
    }
    return info.dli_fname;
#endif
}

void WriteEnvironmentVariable(const std::string& name, const std::string& value) {
#ifdef _WIN32
    SetEnvironmentVariableA(name.c_str(), value.c_str());
#else
    setenv(name.c_str(), value.c_str(), 1); // NOLINT(concurrency-mt-unsafe)
#endif
}

} // namespace

SoleCopy::SoleCopy(std::string_view layer, const void* anchor) {
    const void* resident = anchor != nullptr ? anchor : this;
    const std::string self = FindModuleFile(resident).string();
    if (self.empty()) {
        throw Error(fmt::format("SoleCopy for {} can't find its module; declare it as a static "
                                "object or pass an anchor address inside the library",
                                layer));
    }

    std::string variable = fmt::format("CHRONO_COMPUTE_{}_COPY", layer);
    std::transform(variable.begin(), variable.end(), variable.begin(),
                   [](unsigned char c) { return char(std::toupper(c)); });
    const std::string version(GetBuildInfo().fullVersion);

    const std::string claimed = ReadEnvironmentVariable(variable.c_str());
    const std::optional<Claim> claim = ParseClaim(claimed);
    const bool anotherCopyIsLoaded =
        claim && claim->module != self &&
        FindModuleFile(reinterpret_cast<const void*>(claim->address)).string() == claim->module;
    if (anotherCopyIsLoaded) {
        fmt::print(stderr,
                   "chrono_compute: error: this process loaded two copies of chrono_compute_{}, "
                   "{} ({}) and {} ({}); each copy keeps its own log, profiler and device state, "
                   "so load exactly one\n",
                   layer, claim->module, claim->version, self, version);
        std::abort();
    }

    WriteEnvironmentVariable(
        variable, fmt::format("{}|{}|{:x}", self, version, reinterpret_cast<uintptr_t>(resident)));
}

} // namespace chrono_compute::util

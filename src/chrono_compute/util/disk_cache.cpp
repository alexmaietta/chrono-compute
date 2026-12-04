// SPDX-License-Identifier: BSD-3-Clause
#include "chrono_compute/util/disk_cache.h"

#include <atomic>
#include <chrono>
#include <cstdint>
#include <fstream>
#include <functional>
#include <system_error>
#include <thread>
#include <utility>

#include <fmt/format.h>

#include "chrono_compute/util/environment.h"
#include "chrono_compute/util/log.h"
#include "chrono_compute/util/text.h"

namespace chrono_compute::util {
namespace {

constexpr std::string_view kEntryHeader = "chrono_compute cache 1\n";

std::string MakeTemporarySuffix() {
    static std::atomic<uint64_t> counter{0};
    const size_t thread = std::hash<std::thread::id>{}(std::this_thread::get_id());
    const auto now = std::chrono::steady_clock::now().time_since_epoch().count();
    return fmt::format(".{:x}.{:x}.{:x}.tmp", thread, uint64_t(now), counter++);
}

bool WriteEntry(const std::filesystem::path& path, std::string_view key, std::string_view bytes) {
    std::ofstream file(path, std::ios::binary | std::ios::trunc);
    file << kEntryHeader << key << '\n' << bytes;
    return bool(file.flush());
}

std::optional<std::string> ReadEntry(const std::filesystem::path& path, std::string_view key) {
    std::ifstream file(path, std::ios::binary | std::ios::ate);
    const std::string expected = fmt::format("{}{}\n", kEntryHeader, key);
    const std::streamoff size = file ? std::streamoff(file.tellg()) : 0;
    if (size < std::streamoff(expected.size())) {
        return std::nullopt;
    }

    file.seekg(0);
    std::string preamble(expected.size(), '\0');
    if (!file.read(preamble.data(), std::streamsize(preamble.size())) || preamble != expected) {
        return std::nullopt;
    }

    std::string bytes(size_t(size) - expected.size(), '\0');
    if (!file.read(bytes.data(), std::streamsize(bytes.size()))) {
        return std::nullopt;
    }
    return bytes;
}

} // namespace

DiskCache::DiskCache(std::filesystem::path directory,
                     std::vector<std::filesystem::path> shippedDirectories)
    : m_directory(std::move(directory)), m_shippedDirectories(std::move(shippedDirectories)) {}

std::optional<std::string> DiskCache::Load(std::string_view key) const {
    const std::filesystem::path path = EntryPath(key);
    if (std::optional<std::string> bytes = ReadEntry(path, key)) {
        std::error_code bestEffort;
        std::filesystem::last_write_time(path, std::filesystem::file_time_type::clock::now(),
                                         bestEffort);
        return bytes;
    }

    for (const std::filesystem::path& shipped : m_shippedDirectories) {
        if (std::optional<std::string> bytes = ReadEntry(shipped / path.filename(), key)) {
            return bytes;
        }
    }
    return std::nullopt;
}

void DiskCache::Store(std::string_view key, std::string_view bytes) const {
    const std::filesystem::path path = EntryPath(key);
    const std::filesystem::path temporary = path.string() + MakeTemporarySuffix();
    std::error_code error;
    std::filesystem::create_directories(m_directory, error);

    if (!WriteEntry(temporary, key, bytes)) {
        Log(LogLevel::Debug, fmt::format("can't write {} to the disk cache", temporary.string()));
        std::filesystem::remove(temporary, error);
        return;
    }

    std::filesystem::rename(temporary, path, error);
    if (error) {
        Log(LogLevel::Debug,
            fmt::format("can't add {} to the disk cache: {}", path.string(), error.message()));
        std::filesystem::remove(temporary, error);
    }
}

std::filesystem::path DiskCache::EntryPath(std::string_view key) const {
    return m_directory / (Digest(key) + ".bin");
}

std::filesystem::path UserCacheDirectory() {
    if (const std::string chosen = ReadEnvironmentVariable("CHRONO_COMPUTE_CACHE_DIR");
        !chosen.empty()) {
        return chosen;
    }
#if defined(_WIN32)
    if (const std::string local = ReadEnvironmentVariable("LOCALAPPDATA"); !local.empty()) {
        return std::filesystem::path(local) / "chrono_compute" / "cache";
    }
#elif defined(__APPLE__)
    if (const std::string home = ReadEnvironmentVariable("HOME"); !home.empty()) {
        return std::filesystem::path(home) / "Library" / "Caches" / "chrono_compute";
    }
#else
    if (const std::string cache = ReadEnvironmentVariable("XDG_CACHE_HOME"); !cache.empty()) {
        return std::filesystem::path(cache) / "chrono_compute";
    }
    if (const std::string home = ReadEnvironmentVariable("HOME"); !home.empty()) {
        return std::filesystem::path(home) / ".cache" / "chrono_compute";
    }
#endif
    return std::filesystem::temp_directory_path() / "chrono_compute-cache";
}

} // namespace chrono_compute::util

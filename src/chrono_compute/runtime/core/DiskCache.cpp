// SPDX-License-Identifier: BSD-3-Clause

#include "chrono_compute/runtime/core/DiskCache.h"

#include <algorithm>
#include <cctype>
#include <cstdlib>
#include <fstream>
#include <iomanip>
#include <random>
#include <sstream>
#include <system_error>
#include <vector>

#include "chrono_compute/runtime/core/BuildInfo.h"
#include "chrono_compute/runtime/core/Error.h"
#include "chrono_compute/runtime/core/File.h"

namespace chrono_compute {

namespace {

constexpr const char* folder_prefix = "cc_";
constexpr const char* partial_prefix = "partial_";

struct StoredEntry {
    std::filesystem::path folder;
    std::filesystem::file_time_type used;
    uint64_t size;
};

#if defined(_WIN32)

std::filesystem::path AllowLongPaths(const std::filesystem::path& directory)
{
    const std::wstring local_prefix = L"\\\\?\\";
    const std::wstring share_prefix = L"\\\\";
    const std::wstring absolute = std::filesystem::absolute(directory).make_preferred().wstring();
    if (absolute.rfind(local_prefix, 0) == 0)
        return absolute;
    if (absolute.rfind(share_prefix, 0) == 0)
        return local_prefix + L"UNC\\" + absolute.substr(share_prefix.size());
    return local_prefix + absolute;
}

#else

std::filesystem::path AllowLongPaths(const std::filesystem::path& directory)
{
    return directory;
}

#endif

bool HasPrefix(const std::filesystem::path& path, const char* prefix)
{
    return path.filename().u8string().rfind(prefix, 0) == 0;
}

bool WriteFiles(
    const std::filesystem::path& folder,
    const std::string& name,
    const std::map<std::string, std::string>& files
)
{
    std::error_code error;
    std::filesystem::create_directories(folder, error);
    for (const auto& [extension, bytes] : files)
    {
        std::ofstream file(folder / (name + extension), std::ios::binary);
        file << bytes;
        file.close();
        if (!file)
            return false;
    }
    return !error;
}

uint64_t MeasureFolder(const std::filesystem::path& folder)
{
    uint64_t size = 0;
    std::error_code error;
    for (const auto& file : std::filesystem::directory_iterator(folder, error))
    {
        const uintmax_t bytes = file.file_size(error);
        if (!error)
            size += bytes;
    }
    return size;
}

std::vector<StoredEntry> ListStoredEntries(const std::filesystem::path& directory)
{
    std::vector<StoredEntry> entries;
    std::error_code error;
    for (const auto& item : std::filesystem::directory_iterator(directory, error))
    {
        const bool is_entry = item.is_directory(error) && HasPrefix(item.path(), folder_prefix);
        if (is_entry)
            entries.push_back(
                {item.path(), item.last_write_time(error), MeasureFolder(item.path())}
            );
    }
    return entries;
}

std::filesystem::path ReadEnvironmentPath(const char* name)
{
    const char* value = std::getenv(name);
    return value ? std::filesystem::u8path(value) : std::filesystem::path();
}

std::filesystem::path FindBaseDirectory()
{
    const std::filesystem::path folder = "chrono_compute";

    const std::filesystem::path configured = ReadEnvironmentPath("CHRONO_COMPUTE_CACHE_PATH");
    if (!configured.empty())
        return configured;

    const std::filesystem::path xdg_cache = ReadEnvironmentPath("XDG_CACHE_HOME");
    if (!xdg_cache.empty())
        return xdg_cache / folder;

    const std::filesystem::path local_data = ReadEnvironmentPath("LOCALAPPDATA");
    if (!local_data.empty())
        return local_data / folder / "cache";

    const std::filesystem::path home = ReadEnvironmentPath("HOME");
    if (!home.empty())
        return home / ".cache" / folder;

    return std::filesystem::temp_directory_path() / folder;
}

}  // namespace

std::filesystem::path GetCacheDirectory()
{
    const std::filesystem::path base = std::filesystem::absolute(FindBaseDirectory());
    return (base / std::filesystem::u8path(GetBuildInfo().full_version)).lexically_normal();
}

std::string CacheEntry::GetShortHash() const
{
    constexpr int key_digits = 16;
    constexpr size_t short_digits = 7;

    std::ostringstream hash;
    hash << std::hex << std::setw(key_digits) << std::setfill('0') << key;
    return hash.str().substr(0, short_digits);
}

std::string CacheEntry::GetFolderName() const
{
    const auto is_unsafe = [](unsigned char character) {
        const bool is_punctuation = character == '.' || character == '_' || character == '-';
        return !std::isalnum(character) && !is_punctuation;
    };

    std::string safe_name = name;
    std::replace_if(safe_name.begin(), safe_name.end(), is_unsafe, '_');
    return folder_prefix + safe_name + "_" + GetShortHash();
}

DiskCache::DiskCache(const std::filesystem::path& directory, uint64_t size_limit)
    : m_directory(AllowLongPaths(directory)),
      m_size_limit(size_limit)
{
}

std::optional<std::string> DiskCache::Load(
    const CacheEntry& entry,
    const std::string& extension
) const
{
    const std::string folder = entry.GetFolderName();
    return ReadFile(m_directory / folder / (folder + extension));
}

void DiskCache::MarkUsed(const CacheEntry& entry) const
{
    std::error_code error;
    std::filesystem::last_write_time(
        m_directory / entry.GetFolderName(), std::filesystem::file_time_type::clock::now(), error
    );
}

void DiskCache::Store(
    const CacheEntry& entry,
    const std::map<std::string, std::string>& files
) const
{
    const std::string folder = entry.GetFolderName();
    const std::filesystem::path destination = m_directory / folder;
    const std::filesystem::path partial =
        m_directory / (partial_prefix + folder + "_" + std::to_string(std::random_device()()));

    std::error_code error;
    const bool is_written = WriteFiles(partial, folder, files);
    if (!is_written)
    {
        std::filesystem::remove_all(partial, error);
        throw Error(
            "Could not write the cache entry {}, set CHRONO_COMPUTE_CACHE_PATH to a writable "
            "directory with free space",
            destination.u8string()
        );
    }

    std::filesystem::remove_all(destination, error);
    std::filesystem::rename(partial, destination, error);
    std::filesystem::remove_all(partial, error);

    Trim(folder);
}

void DiskCache::Clear() const
{
    std::error_code error;
    for (const auto& item : std::filesystem::directory_iterator(m_directory, error))
    {
        const bool is_cached =
            HasPrefix(item.path(), folder_prefix) || HasPrefix(item.path(), partial_prefix);
        if (item.is_directory(error) && is_cached)
            std::filesystem::remove_all(item.path(), error);
    }
}

void DiskCache::Trim(const std::string& kept_folder) const
{
    std::vector<StoredEntry> entries = ListStoredEntries(m_directory);
    std::sort(
        entries.begin(), entries.end(), [](const StoredEntry& left, const StoredEntry& right) {
            return left.used < right.used;
        }
    );

    uint64_t total = 0;
    for (const StoredEntry& entry : entries)
        total += entry.size;

    std::error_code error;
    for (const StoredEntry& entry : entries)
    {
        if (total <= m_size_limit)
            return;
        if (entry.folder.filename().u8string() == kept_folder)
            continue;

        std::filesystem::remove_all(entry.folder, error);
        total -= entry.size;
    }
}

}  // namespace chrono_compute

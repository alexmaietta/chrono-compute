// SPDX-License-Identifier: BSD-3-Clause

#include "chrono_compute/runtime/core/KernelCache.h"

#include <atomic>
#include <mutex>

#include "chrono_compute/runtime/core/DiskCache.h"

namespace chrono_compute {

namespace {

std::mutex directory_mutex;
std::filesystem::path chosen_directory;
constexpr uint64_t gibibyte = uint64_t(1) << 30;
std::atomic<uint64_t> size_limit = gibibyte;

}  // namespace

std::filesystem::path GetKernelCacheDirectory()
{
    const std::lock_guard<std::mutex> lock(directory_mutex);
    if (!chosen_directory.empty())
        return chosen_directory;

    return GetCacheDirectory() / "kernels";
}

void SetKernelCacheDirectory(const std::filesystem::path& directory)
{
    const std::lock_guard<std::mutex> lock(directory_mutex);
    chosen_directory = std::filesystem::absolute(directory).lexically_normal();
}

uint64_t GetKernelCacheSizeLimit()
{
    return size_limit;
}

void SetKernelCacheSizeLimit(uint64_t bytes)
{
    size_limit = bytes;
}

void ClearKernelCache()
{
    DiskCache(GetKernelCacheDirectory(), GetKernelCacheSizeLimit()).Clear();
}

}  // namespace chrono_compute

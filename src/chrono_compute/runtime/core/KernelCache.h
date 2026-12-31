// SPDX-License-Identifier: BSD-3-Clause

#pragma once

#include <cstdint>
#include <filesystem>

namespace chrono_compute {

std::filesystem::path GetKernelCacheDirectory();
void SetKernelCacheDirectory(const std::filesystem::path& directory);
uint64_t GetKernelCacheSizeLimit();
void SetKernelCacheSizeLimit(uint64_t bytes);
void ClearKernelCache();

}  // namespace chrono_compute

// SPDX-License-Identifier: BSD-3-Clause

#include <chrono>
#include <filesystem>
#include <memory>
#include <string>
#include <vector>

#include <gtest/gtest.h>

#include "chrono_compute/runtime/backends/IDevice.h"
#include "chrono_compute/runtime/backends/IKernel.h"
#include "chrono_compute/runtime/backends/KernelCode.h"
#include "chrono_compute/runtime/module/Module.h"
#include "support/DeviceTest.h"
#include "support/TemporaryKernelCache.h"

using namespace chrono_compute;

namespace {

using BACKENDS_kernel = DeviceTest;

constexpr const char* fill_sevens = R"slang(
#include "chrono_compute/runtime/types/ArrayView.h"

[shader("compute")]
[numthreads(1, 1, 1)]
void FillSevens(uniform ArrayView<int> values, uint3 thread: SV_DispatchThreadID)
{
    values[thread.x] = 7;
}
)slang";

std::vector<std::filesystem::path> ListKernelEntries(const TemporaryKernelCache& cache)
{
    std::vector<std::filesystem::path> entries;
    for (const std::filesystem::path& entry : cache.ListEntries())
    {
        const bool is_kernel = entry.filename().u8string().rfind("cc_FillSevens_", 0) == 0;
        if (is_kernel)
            entries.push_back(entry);
    }
    return entries;
}

}  // namespace

TEST_F(BACKENDS_kernel, stores_one_entry_per_kernel_in_the_kernel_cache)
{
    const TemporaryKernelCache cache;
    const Module module(fill_sevens);
    const KernelCode code = module.GetKernel("FillSevens").GetCode();
    IDevice& backend = GetDevice().GetBackend();

    const std::unique_ptr<IKernel> kernel = backend.CreateKernel(code);
    const std::unique_ptr<IKernel> twin = backend.CreateKernel(code);

    EXPECT_EQ(ListKernelEntries(cache).size(), 1u);
}

TEST_F(BACKENDS_kernel, reuses_a_stored_kernel)
{
    const TemporaryKernelCache cache;
    const Module module(fill_sevens);
    const KernelCode code = module.GetKernel("FillSevens").GetCode();
    IDevice& backend = GetDevice().GetBackend();
    const std::unique_ptr<IKernel> kernel = backend.CreateKernel(code);
    const std::filesystem::path entry = ListKernelEntries(cache).at(0);
    const std::filesystem::path binary = *std::filesystem::directory_iterator(entry);
    const std::filesystem::file_time_type stored = std::filesystem::last_write_time(binary);

    const std::unique_ptr<IKernel> twin = backend.CreateKernel(code);

    EXPECT_EQ(std::filesystem::last_write_time(binary), stored);
}

TEST_F(BACKENDS_kernel, marks_a_reused_kernel_as_recently_used)
{
    const TemporaryKernelCache cache;
    const Module module(fill_sevens);
    const KernelCode code = module.GetKernel("FillSevens").GetCode();
    IDevice& backend = GetDevice().GetBackend();
    const std::unique_ptr<IKernel> kernel = backend.CreateKernel(code);
    const std::filesystem::path entry = ListKernelEntries(cache).at(0);
    const std::filesystem::file_time_type old =
        std::filesystem::file_time_type::clock::now() - std::chrono::hours(1);
    std::filesystem::last_write_time(entry, old);

    const std::unique_ptr<IKernel> twin = backend.CreateKernel(code);

    EXPECT_GT(std::filesystem::last_write_time(entry), old);
}

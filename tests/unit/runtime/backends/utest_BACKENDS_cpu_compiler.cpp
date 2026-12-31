// SPDX-License-Identifier: BSD-3-Clause

#include <cstdint>
#include <filesystem>
#include <fstream>
#include <optional>
#include <string>

#include <gtest/gtest.h>

#include "chrono_compute/runtime/backends/cpu/CpuCompiler.h"
#include "chrono_compute/runtime/backends/cpu/CpuKernel.h"
#include "chrono_compute/runtime/core/Error.h"
#include "chrono_compute/runtime/core/KernelCache.h"
#include "chrono_compute/runtime/core/TemporaryFolder.h"
#include "support/Environment.h"

using namespace chrono_compute;

namespace {

constexpr std::string_view store_value = R"cuda(
extern "C" __global__ void StoreValue(int value, int * target)
{
    *(target + blockIdx.x) = value;
}
)cuda";

KernelCode DescribeStoreValue()
{
    static constexpr size_t offsets[] = {0, 8};
    KernelCode code = {};
    code.name = "StoreValue";
    code.block_shape = {1, 1, 1};
    code.parameter_size = 16;
    code.parameter_offsets = offsets;
    code.parameter_count = 2;
    code.cuda_source = store_value.data();
    code.cuda_size = store_value.size();
    return code;
}

int32_t RunStoreValue(int32_t value)
{
    struct Parameters {
        int32_t value;
        int32_t* target;
    };
    int32_t stored = 0;
    const Parameters parameters = {value, &stored};
    CpuPool pool(1);

    const CpuKernel kernel(DescribeStoreValue(), {});
    kernel.Run(pool, {1, 1, 1}, reinterpret_cast<const std::byte*>(&parameters));
    return stored;
}

std::optional<std::filesystem::path> FindCachedImage(const std::filesystem::path& directory)
{
    for (const auto& file : std::filesystem::recursive_directory_iterator(directory))
    {
        if (file.path().extension() == ".so")
            return file.path();
    }
    return std::nullopt;
}

}  // namespace

class BACKENDS_cpu_compiler : public testing::Test {
  protected:
    void SetUp() override
    {
        SetKernelCacheDirectory(cache.GetPath());
    }

    void TearDown() override
    {
        SetKernelCacheDirectory(previous_cache);
        ClearEnvironment(compiler_variable);
    }

    static constexpr const char* compiler_variable = "CHRONO_COMPUTE_CXX";
    const std::filesystem::path previous_cache = GetKernelCacheDirectory();
    const TemporaryFolder cache;
};

TEST_F(BACKENDS_cpu_compiler, compiles_a_kernel_once_and_loads_it_from_the_cache_afterwards)
{
    EXPECT_EQ(RunStoreValue(7), 7);
    const std::optional<std::filesystem::path> image = FindCachedImage(cache.GetPath());
    ASSERT_TRUE(image);
    const auto stored_at = std::filesystem::last_write_time(*image);

    EXPECT_EQ(RunStoreValue(8), 8);

    EXPECT_EQ(std::filesystem::last_write_time(*image), stored_at);
}

TEST_F(BACKENDS_cpu_compiler, compiles_again_when_the_cached_image_is_damaged)
{
    EXPECT_EQ(RunStoreValue(7), 7);
    const std::optional<std::filesystem::path> image = FindCachedImage(cache.GetPath());
    ASSERT_TRUE(image);
    std::ofstream(*image, std::ios::trunc) << "damaged";

    EXPECT_EQ(RunStoreValue(8), 8);

    EXPECT_GT(std::filesystem::file_size(*image), std::string("damaged").size());
}

TEST_F(BACKENDS_cpu_compiler, names_the_variable_to_set_when_the_compiler_doesnt_run)
{
    SetEnvironment(compiler_variable, "/nowhere/c++");

    try
    {
        const CpuCompiler compiler;
        FAIL() << "A compiler that doesn't exist was accepted";
    }
    catch (const UnsupportedError& error)
    {
        const std::string message = error.what();
        EXPECT_NE(message.find("/nowhere/c++"), std::string::npos) << message;
        EXPECT_NE(message.find(compiler_variable), std::string::npos) << message;
    }
}

TEST_F(BACKENDS_cpu_compiler, reports_what_the_compiler_says_about_broken_source)
{
    const CpuCompiler compiler;

    try
    {
        compiler.Compile("Broken", "int broken = undeclared_name;\n");
        FAIL() << "Broken source compiled";
    }
    catch (const DriverError& error)
    {
        const std::string message = error.what();
        EXPECT_NE(message.find("Broken"), std::string::npos) << message;
        EXPECT_NE(message.find("undeclared_name"), std::string::npos) << message;
    }
}

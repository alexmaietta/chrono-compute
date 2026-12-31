// SPDX-License-Identifier: BSD-3-Clause

#include <string>

#include <gtest/gtest.h>

#include "chrono_compute/runtime/backends/cuda_hip/DriverCompiler.h"

using namespace chrono_compute;

namespace {

bool Contains(const std::string& text, const std::string& part)
{
    return text.find(part) != std::string::npos;
}

}  // namespace

TEST(BACKENDS_driver_compiler, keeps_only_the_selected_kernel_as_an_entry_point)
{
    const std::string source = ComposeSource(
        "extern \"C\" __global__ void Fill(int a) {}\n"
        "extern \"C\" __global__ void FillBytes(int a) {}\n",
        "Fill"
    );

    EXPECT_TRUE(Contains(source, "extern \"C\" __global__ void Fill("));
    EXPECT_TRUE(Contains(source, "static __device__ void FillBytes("));
}

TEST(BACKENDS_driver_compiler, defines_the_globals_that_kernels_declare)
{
    const std::string definition = "extern \"C\" { __constant__";

    EXPECT_TRUE(Contains(
        CompleteSource("extern \"C\" __constant__ Globals SLANG_globalParams;\n"), definition
    ));
    EXPECT_FALSE(Contains(CompleteSource("struct Globals {};\n"), definition));
}

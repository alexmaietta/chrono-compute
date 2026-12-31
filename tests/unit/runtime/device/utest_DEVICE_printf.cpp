// SPDX-License-Identifier: BSD-3-Clause

#include <algorithm>
#include <cstdint>
#include <sstream>
#include <string>
#include <vector>

#include <gtest/gtest.h>

#include "chrono_compute/runtime/array/Array.h"
#include "chrono_compute/runtime/core/Error.h"
#include "chrono_compute/runtime/device/Capture.h"
#include "chrono_compute/runtime/device/Stream.h"
#include "chrono_compute/runtime/module/Launch.h"
#include "chrono_compute/runtime/module/Module.h"
#include "support/DeviceTest.h"

using namespace chrono_compute;

namespace {

const std::string printing_kernels = R"slang(
#include "chrono_compute/runtime/types/ArrayView.h"
#include "chrono_compute/runtime/types/Printf.h"

[shader("compute")]
[numthreads(1, 1, 1)]
void PrintScalars(uint3 thread: SV_DispatchThreadID)
{
    Printf("%d %5.2f|%-4u|%x 100%%\n", -3, 1.5, 7u, -1);
    Printf("%lld %llu %g %c\n", -5000000000ll, 5000000000ull, 0.5h, 65);
}

[shader("compute")]
[numthreads(1, 1, 1)]
void PrintAggregates(uint3 thread: SV_DispatchThreadID)
{
    Vector<int, 5> counts = {{1, 2, 3, 4, 5}};
    Printf("%g %d\n", Vec3(1, 2, 3), counts);
    Printf("%g\n", float2x2(1, 2, 3, 4));
    Printf("%g\n", Transform(Vec3(1, 2, 3), Quat(0, 0, 0, 1)));
}

[shader("compute")]
[numthreads(64, 1, 1)]
void PrintParity(uniform ArrayView<int> values, uint3 thread: SV_DispatchThreadID)
{
    int i = int(thread.x);
    if (i >= Length(values))
        return;

    if (values[i] % 2 == 0)
        Printf("%d is even\n", values[i]);
    else
        Printf("%d is odd\n", values[i]);
}

[shader("compute")]
[numthreads(1, 1, 1)]
void PrintTooFew(uint3 thread: SV_DispatchThreadID)
{
    Printf("%d %d\n", 1);
}

[shader("compute")]
[numthreads(64, 1, 1)]
void PrintFlood(uint3 thread: SV_DispatchThreadID)
{
    Printf("x\n");
}
)slang";

class DEVICE_printf : public DeviceTest {
  protected:
    void SetUp() override
    {
        SetKernelMode(KernelMode::Debug);
    }

    void TearDown() override
    {
        SetKernelMode(KernelMode::Release);
    }

    static Kernel GetKernel(const char* name)
    {
        return Module(printing_kernels).GetKernel(name);
    }

    static std::string PrintAtSynchronize(const Stream& stream)
    {
        testing::internal::CaptureStdout();
        stream.Synchronize();
        return testing::internal::GetCapturedStdout();
    }

    static std::vector<std::string> SortLines(const std::string& text)
    {
        std::istringstream stream(text);
        std::vector<std::string> lines;
        for (std::string line; std::getline(stream, line);)
            lines.push_back(line);
        std::sort(lines.begin(), lines.end());
        return lines;
    }
};

}  // namespace

TEST_F(DEVICE_printf, formats_scalars_like_printf)
{
    const Stream stream = GetStream();

    Launch(GetKernel("PrintScalars"), {1, 1, 1}, {}, stream);

    EXPECT_EQ(
        PrintAtSynchronize(stream), "-3  1.50|7   |ffffffff 100%\n-5000000000 5000000000 0.5 A\n"
    );
    EXPECT_EQ(PrintAtSynchronize(stream), "");
}

TEST_F(DEVICE_printf, applies_a_conversion_to_every_component)
{
    const Stream stream = GetStream();

    Launch(GetKernel("PrintAggregates"), {1, 1, 1}, {}, stream);

    EXPECT_EQ(
        PrintAtSynchronize(stream),
        "(1, 2, 3) (1, 2, 3, 4, 5)\n(1, 2, 3, 4)\n(1, 2, 3, 0, 0, 0, 1)\n"
    );
}

TEST_F(DEVICE_printf, prints_once_per_thread_and_replay)
{
    const Stream stream = GetStream();
    const Array<int32_t> values(std::vector<int32_t>{1, 2, 3}, stream);
    const Kernel kernel = GetKernel("PrintParity");
    const std::vector<std::string> expected = {"1 is odd", "2 is even", "3 is odd"};

    Launch(kernel, {3, 1, 1}, {values}, stream);
    EXPECT_EQ(SortLines(PrintAtSynchronize(stream)), expected);

    ScopedCapture capture(stream);
    Launch(kernel, {3, 1, 1}, {values}, stream);
    const Graph graph = capture.End();
    CaptureLaunch(graph, stream);
    EXPECT_EQ(SortLines(PrintAtSynchronize(stream)), expected);
}

TEST_F(DEVICE_printf, prints_nothing_in_release_mode)
{
    const Stream stream = GetStream();
    const Array<int32_t> values(std::vector<int32_t>{1, 2, 3}, stream);
    SetKernelMode(KernelMode::Release);

    Launch(GetKernel("PrintParity"), {3, 1, 1}, {values}, stream);

    EXPECT_EQ(PrintAtSynchronize(stream), "");
}

TEST_F(DEVICE_printf, reports_a_format_that_does_not_match_its_values_once)
{
    const Stream stream = GetStream();

    Launch(GetKernel("PrintTooFew"), {1, 1, 1}, {}, stream);

    EXPECT_THROW(stream.Synchronize(), ArgumentError);
    EXPECT_NO_THROW(stream.Synchronize());
}

TEST_F(DEVICE_printf, keeps_what_fits_and_prints_again_after_an_overflow)
{
    constexpr uint32_t thread_count = 200000;
    constexpr size_t log_capacity = 131072;
    const Stream stream = GetStream();

    Launch(GetKernel("PrintFlood"), {thread_count, 1, 1}, {}, stream);
    EXPECT_EQ(PrintAtSynchronize(stream).size(), log_capacity * 2);

    Launch(GetKernel("PrintAggregates"), {1, 1, 1}, {}, stream);
    EXPECT_EQ(SortLines(PrintAtSynchronize(stream)).size(), 3u);
}

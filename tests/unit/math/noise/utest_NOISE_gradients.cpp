// SPDX-License-Identifier: BSD-3-Clause

#include <vector>

#include <gtest/gtest.h>

#include "chrono_compute/autodiff/GradCheck.h"
#include "chrono_compute/runtime/array/Array.h"
#include "chrono_compute/runtime/device/Stream.h"
#include "chrono_compute/runtime/module/Launch.h"
#include "chrono_compute/runtime/module/Module.h"
#include "support/DeviceTest.h"

using namespace chrono_compute;

namespace {

using NOISE_gradients = DeviceTest;

constexpr const char* source = R"slang(
#include "chrono_compute/math/noise/GradientNoise.slang"
#include "chrono_compute/runtime/array/GradArrayView.h"

[Differentiable]
[shader("compute")]
[numthreads(1, 1, 1)]
void EvaluateNoise(uniform GradArrayView<Vec4> points, uniform GradArrayView<Vec4> values)
{
    Vec4 p = points[0];
    values[0] = Vec4(Noise(7u, p.x), Noise(7u, p.xy), Noise(7u, p.xyz), Noise(7u, p));
    values[1] = Vec4(Pnoise(7u, p.x, 3), Pnoise(7u, p.xy, 3, 4), Pnoise(7u, p.xyz, 3, 4, 5), Pnoise(7u, p, 3, 4, 5, 2));
    values[2] = Vec4(Curlnoise(7u, p.xy), Curlnoise(7u, p.xyz).xy);
    values[3] = Vec4(Curlnoise(7u, p, { 2u, 2.0f, 0.5f }), 0.0f);
}
)slang";

}  // namespace

TEST_F(NOISE_gradients, follow_plain_periodic_and_curl_noise)
{
    const Kernel kernel = Module(source).GetKernel("EvaluateNoise");
    const auto run = [&](const std::vector<AnyArray>& inputs) {
        const AnyArray values = Zeros<Vec4>({4}, GetStream()).WithGrad(GetStream());
        Launch(kernel, {1, 1, 1}, {inputs[0], values}, GetStream());
        return std::vector<AnyArray>{values};
    };
    const std::vector<Vec4> points = {{0.3f, -0.6f, 1.4f, 0.2f}};

    autodiff::GradCheck(run, {Array<Vec4>(points, GetStream()).WithGrad(GetStream())}, GetStream());
}

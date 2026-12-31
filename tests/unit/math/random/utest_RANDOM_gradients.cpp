// SPDX-License-Identifier: BSD-3-Clause

#include <cstdint>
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

using RANDOM_gradients = DeviceTest;

constexpr const char* source = R"slang(
#include "chrono_compute/math/random/Warps.slang"
#include "chrono_compute/runtime/array/GradArrayView.h"

[Differentiable]
[shader("compute")]
[numthreads(1, 1, 1)]
void MapSamples(uniform GradArrayView<Vec3> inputs, uniform GradArrayView<Vec3> outputs)
{
    Vec3 u = inputs[0];
    outputs[0] = Vec3(SampleUnitDisk(u.xy), 0.0f);
    outputs[1] = Vec3(SampleUnitDisk(u.yx), 0.0f);
    outputs[2] = Vec3(SampleUnitRing(u.x), 0.0f);
    outputs[3] = Vec3(SampleRing(u.xy, inputs[1].x, inputs[1].y), 0.0f);
    outputs[4] = SampleUnitSphereSurface(u.xy);
    outputs[5] = SampleUnitHemisphereSurface(u.xy);
    outputs[6] = SampleCosineHemisphere(u.xy);
    outputs[7] = SampleUnitSphere(u);
    outputs[8] = SampleUnitHemisphere(u);
    outputs[9] = Vec3(SampleUnitSquare(u.xy), 0.0f) + SampleUnitCube(u);
    outputs[10] = Vec3(SampleTriangle(u.xy), 0.0f);
    outputs[11] = Vec3(EvalCosineHemispherePdf(u), EvalTrianglePdf(inputs[0], inputs[1], inputs[2]), 0.0f);
}
)slang";

}  // namespace

TEST_F(RANDOM_gradients, follow_samples_mapped_to_every_domain)
{
    const Kernel kernel = Module(source).GetKernel("MapSamples");
    const auto run = [&](const std::vector<AnyArray>& inputs) {
        const AnyArray outputs = Zeros<Vec3>({12}, GetStream()).WithGrad(GetStream());
        Launch(kernel, {1, 1, 1}, {inputs[0], outputs}, GetStream());
        return std::vector<AnyArray>{outputs};
    };
    const std::vector<Vec3> inputs = {{0.3f, 0.6f, 0.4f}, {0.5f, 1.5f, 0.2f}, {1.4f, 0.1f, 0.9f}};

    autodiff::GradCheck(run, {Array<Vec3>(inputs, GetStream()).WithGrad(GetStream())}, GetStream());
}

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

constexpr const char* source = R"slang(
#include "chrono_compute/math/Decompositions.slang"
#include "chrono_compute/math/ErrorFunctions.slang"
#include "chrono_compute/math/Matrices.slang"
#include "chrono_compute/math/Rotations.slang"
#include "chrono_compute/math/Scalars.slang"
#include "chrono_compute/math/Vectors.slang"
#include "chrono_compute/runtime/array/GradArrayView.h"

[Differentiable]
[shader("compute")]
[numthreads(1, 1, 1)]
void EvaluateScalars(uniform GradArrayView<Vec3> inputs, uniform GradArrayView<Vec3> outputs)
{
    Vec3 x = inputs[0];
    outputs[0] = Vec3(Erf(x.x), Erfc(x.y), Cbrt(x.z));
    outputs[1] = Vec3(Erfinv(x.x), Erfcinv(x.y), NormHuber(x, 0.4f));
    outputs[2] = Vec3(NormL1(x), NormPseudoHuber(x, 0.4f), 0.0f);
}

[Differentiable]
[shader("compute")]
[numthreads(1, 1, 1)]
void Factorize(uniform GradArrayView<Vec3> inputs, uniform GradArrayView<Vec3> outputs)
{
    Mat33 m = MatrixFromCols(inputs[0], inputs[1], inputs[2]);
    let svd = Svd(m);
    outputs[0] = svd.sigma;
    outputs[1] = mul(svd.u, Vec3(1.0f, 2.0f, 3.0f));
    outputs[2] = mul(svd.v, Vec3(3.0f, 2.0f, 1.0f));

    let qr = Qr(m);
    outputs[3] = mul(qr.q, Vec3(1.0f, 2.0f, 3.0f));
    outputs[4] = mul(qr.r, Vec3(1.0f, 2.0f, 3.0f));

    let eig = Eig(m + transpose(m));
    outputs[5] = eig.values;
    outputs[6] = mul(eig.vectors, Vec3(1.0f, 2.0f, 3.0f));
    outputs[7] = mul(Inverse(m), Vec3(1.0f, 2.0f, 3.0f));
}

[Differentiable]
[shader("compute")]
[numthreads(1, 1, 1)]
void Rotate(uniform GradArrayView<Vec3> inputs, uniform GradArrayView<Vec3> outputs)
{
    Quat between = QuatBetweenVectors(normalize(inputs[0]), normalize(inputs[1]));
    outputs[0] = QuatRotate(between, inputs[2]);

    Quat turn = QuatFromEuler(inputs[2], 0, 1, 2);
    outputs[1] = QuatToEuler(turn, 2, 1, 0);
    outputs[2] = QuatRotate(QuatTwist(normalize(inputs[0]), turn), inputs[1]);
    outputs[3] = Vec3(QuatTwistAngle(normalize(inputs[0]), turn), 0.0f, 0.0f);
}
)slang";

class MATH_gradients : public DeviceTest {
  protected:
    static void CheckKernel(const char* name, const std::vector<Vec3>& inputs)
    {
        const Kernel kernel = Module(source).GetKernel(name);
        const auto run = [&](const std::vector<AnyArray>& arrays) {
            const AnyArray outputs = Zeros<Vec3>({8}, GetStream()).WithGrad(GetStream());
            Launch(kernel, {1, 1, 1}, {arrays[0], outputs}, GetStream());
            return std::vector<AnyArray>{outputs};
        };
        autodiff::GradCheck(
            run, {Array<Vec3>(inputs, GetStream()).WithGrad(GetStream())}, GetStream()
        );
    }
};

}  // namespace

TEST_F(MATH_gradients, follow_scalar_functions_and_norms)
{
    CheckKernel("EvaluateScalars", {{0.3f, 0.7f, -0.9f}});
}

TEST_F(MATH_gradients, follow_factors_and_inverses)
{
    CheckKernel("Factorize", {{2.0f, 0.3f, -0.4f}, {0.2f, 1.1f, 0.5f}, {-0.3f, 0.1f, 0.5f}});
}

TEST_F(MATH_gradients, follow_rotations)
{
    CheckKernel("Rotate", {{1.0f, 0.2f, -0.3f}, {0.4f, 1.0f, 0.3f}, {0.3f, -0.4f, 0.5f}});
}

// SPDX-License-Identifier: BSD-3-Clause

#include <cstddef>
#include <cstdint>
#include <optional>
#include <string>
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

using TYPES_gradients = DeviceTest;

constexpr const char* source = R"slang(
#include "chrono_compute/runtime/array/GradArrayView.h"

static const Vec3 weights = Vec3(1.0f, -2.0f, 0.5f);
static const Vec4 long_weights = Vec4(1.0f, -2.0f, 0.5f, 0.25f);

[Differentiable]
Vec3 ReadVector(no_diff GradArrayView<float> inputs, no_diff int first)
{
    return Vec3(inputs[first], inputs[first + 1], inputs[first + 2]);
}

[Differentiable]
Quat ReadQuaternion(no_diff GradArrayView<float> inputs, no_diff int first)
{
    return Quat(ReadVector(inputs, first), inputs[first + 3]);
}

[Differentiable]
float Weigh(Vec3 v)
{
    return dot(v, weights);
}

[Differentiable]
float Weigh(Quat q)
{
    return dot(Vec4(q.x, q.y, q.z, q.w), long_weights);
}

[Differentiable]
float Weigh(Transform t)
{
    return Weigh(t.p) + Weigh(t.q);
}

[Differentiable]
float Weigh(SpatialVector a)
{
    return Weigh(SpatialTop(a)) + 3.0f * Weigh(SpatialBottom(a));
}

[Differentiable]
float WeighRebuilt(Quat q)
{
    return Weigh(QuatFromMatrix(QuatToMatrix(q)));
}

[Differentiable]
[shader("compute")]
[numthreads(1, 1, 1)]
void Quaternions(uniform GradArrayView<float> inputs, uniform GradArrayView<float> outputs)
{
    Quat a = ReadQuaternion(inputs, 0);
    Quat b = ReadQuaternion(inputs, 4);
    Vec3 v = ReadVector(inputs, 8);
    AxisAngle<float> turn = QuatToAxisAngle(a);

    outputs[0] = Weigh(QuatRotate(a, v));
    outputs[1] = Weigh(QuatRotateInverse(a, v));
    outputs[2] = Weigh(a * b);
    outputs[3] = Weigh(QuatFromAxisAngle(v, inputs[11]));
    outputs[4] = Weigh(turn.axis) + turn.angle;
    outputs[5] = Weigh(QuatFromRpy(v));
    outputs[6] = Weigh(QuatToRpy(a));
    outputs[7] = Weigh(QuatSlerp(a, b, inputs[11]));
    outputs[8] = Weigh(mul(QuatToMatrix(a), v));
    outputs[9] = WeighRebuilt(Quat(a.x, a.y, a.z, a.w));
    outputs[10] = WeighRebuilt(Quat(a.w, a.y, a.z, a.x));
    outputs[11] = WeighRebuilt(Quat(a.x, a.w, a.z, a.y));
    outputs[12] = WeighRebuilt(Quat(a.x, a.y, a.w, a.z));
    outputs[13] = QuatDot(a, b);
}

[Differentiable]
[shader("compute")]
[numthreads(1, 1, 1)]
void Transforms(uniform GradArrayView<float> inputs, uniform GradArrayView<float> outputs)
{
    Transform a = Transform(ReadVector(inputs, 0), ReadQuaternion(inputs, 3));
    Transform b = Transform(ReadVector(inputs, 7), ReadQuaternion(inputs, 10));

    outputs[0] = Weigh(TransformPoint(a, b.p));
    outputs[1] = Weigh(TransformVector(a, b.p));
    outputs[2] = Weigh(a * b);
    outputs[3] = Weigh(TransformInverse(a));
    outputs[4] = Weigh(mul(TransformToMatrix(a), Vec4(b.p, 1.0f)).xyz);
    outputs[5] = Weigh(TransformFromMatrix(TransformToMatrix(a)));
}

[Differentiable]
[shader("compute")]
[numthreads(1, 1, 1)]
void SpatialVectors(uniform GradArrayView<float> inputs, uniform GradArrayView<float> outputs)
{
    SpatialVector a = MakeSpatialVector(ReadVector(inputs, 0), ReadVector(inputs, 3));
    SpatialVector b = MakeSpatialVector(ReadVector(inputs, 6), ReadVector(inputs, 9));
    Transform t = Transform(ReadVector(inputs, 12), ReadQuaternion(inputs, 15));

    outputs[0] = Weigh(a + b);
    outputs[1] = Weigh(a - b);
    outputs[2] = Weigh(-a);
    outputs[3] = Weigh(a * inputs[6]);
    outputs[4] = Weigh(inputs[6] * a);
    outputs[5] = SpatialDot(a, b);
    outputs[6] = Weigh(SpatialCross(a, b));
    outputs[7] = Weigh(SpatialCrossDual(a, b));
    outputs[8] = Weigh(TransformTwist(t, a));
    outputs[9] = Weigh(TransformWrench(t, a));
    outputs[10] = Weigh(VelocityAtPoint(a, SpatialTop(b)));
}

[Differentiable]
[shader("compute")]
[numthreads(1, 1, 1)]
void ApplySpatialMatrix(uniform GradArrayView<float> inputs, uniform GradArrayView<float> outputs)
{
    Mat33 rotation = Mat33(0.0f, -1.0f, 0.0f, 1.0f, 0.0f, 0.0f, 0.0f, 0.0f, 1.0f);
    SpatialVector a = MakeSpatialVector(ReadVector(inputs, 0), ReadVector(inputs, 3));
    outputs[0] = Weigh((no_diff SpatialAdjoint(rotation, 2.0f * rotation)) * a);
}

[Differentiable]
[shader("compute")]
[numthreads(1, 1, 1)]
void SpatialComponents(uniform GradArrayView<float> inputs, uniform GradArrayView<float> outputs)
{
    SpatialVector a = MakeSpatialVector(ReadVector(inputs, 0), ReadVector(inputs, 3));
    a[1] = a[0] * a[5];
    [ForceUnroll] for (int component = 2; component < 5; ++component)
        a[component] = a[component - 1] * inputs[component];
    outputs[0] = Weigh(a);
}

[Differentiable]
[shader("compute")]
[numthreads(1, 1, 1)]
void Spread<T : IGradientElement>(uniform GradArrayView<T> value,
                                  uniform GradArrayView<T> copies,
                                  uint3 thread: SV_DispatchThreadID)
{
    copies[int(thread.x)] = value[0];
}
)slang";

const Module& GetModule()
{
    static const Module module(source);
    return module;
}

void ExpectFiniteDifferences(
    const std::string& name,
    const std::vector<float>& inputs,
    int32_t output_count,
    const Stream& stream
)
{
    const auto launch = [&](const std::vector<AnyArray>& arrays) {
        const Array<float> outputs = Zeros<float>({output_count}, stream).WithGrad(stream);
        Launch(GetModule().GetKernel(name), {1, 1, 1}, {arrays[0], outputs}, stream);
        return std::vector<AnyArray>{outputs};
    };
    const autodiff::GradCheckOptions options = {std::nullopt, 3e-3, 3e-3};
    EXPECT_NO_THROW(
        autodiff::GradCheck(
            launch, {Array<float>(inputs, stream).WithGrad(stream)}, stream, options
        )
    ) << name;
}

template <typename T>
std::vector<float> SumSlopesOfTwoThreads(const std::string& type, const Stream& stream)
{
    constexpr int32_t scalar_count = sizeof(T) / sizeof(float);
    std::vector<float> slopes;
    for (int32_t index = 0; index < 2 * scalar_count; ++index)
        slopes.push_back(static_cast<float>(index));

    const DataType& dtype = dtype_for<T>;
    const AnyArray grads = Empty({2}, dtype, stream.GetDevice());
    grads.GetBuffer().Write(0, slopes.data(), slopes.size() * sizeof(float), stream);
    const AnyArray value = Zeros({1}, dtype, stream).WithGrad(stream);
    const AnyArray copies = Zeros({2}, dtype, stream).WithGrad(grads);

    const Kernel spread = GetModule().GetKernel("Spread").Specialize({type});
    Launch(spread.GetBackward(), {2, 1, 1}, {value, copies}, stream);

    std::vector<float> summed(scalar_count);
    value.GetGrad()->GetBuffer().Read(0, summed.data(), sizeof(T), stream);
    return summed;
}

std::vector<float> ListExpectedSums(int32_t scalar_count)
{
    std::vector<float> sums;
    for (int32_t index = 0; index < scalar_count; ++index)
        sums.push_back(static_cast<float>(2 * index + scalar_count));
    return sums;
}

}  // namespace

TEST_F(TYPES_gradients, quaternions_match_finite_differences)
{
    ExpectFiniteDifferences(
        "Quaternions",
        {0.1f, 0.2f, -0.3f, 0.9f, 0.4f, -0.1f, 0.2f, 0.85f, 0.6f, -0.5f, 0.7f, 0.35f},
        14,
        GetStream()
    );
}

TEST_F(TYPES_gradients, transforms_match_finite_differences)
{
    ExpectFiniteDifferences(
        "Transforms",
        {0.5f, -1.0f, 0.75f, 0.1f, 0.2f, -0.3f, 0.9f, 1.0f, 0.25f, -0.5f, 0.4f, -0.1f, 0.2f, 0.85f},
        6,
        GetStream()
    );
}

TEST_F(TYPES_gradients, spatial_vectors_match_finite_differences)
{
    ExpectFiniteDifferences(
        "SpatialVectors",
        {1.0f,
         -0.5f,
         0.25f,
         0.75f,
         0.5f,
         -1.0f,
         0.3f,
         0.6f,
         -0.9f,
         0.2f,
         -0.4f,
         0.8f,
         0.5f,
         -1.0f,
         0.7f,
         0.1f,
         0.2f,
         -0.3f,
         0.9f},
        11,
        GetStream()
    );
    ExpectFiniteDifferences(
        "ApplySpatialMatrix", {1.0f, -0.5f, 0.25f, 0.75f, 0.5f, -1.0f}, 1, GetStream()
    );
    ExpectFiniteDifferences(
        "SpatialComponents", {1.0f, -0.5f, 0.25f, 0.75f, 0.5f, -1.0f}, 1, GetStream()
    );
}

TEST_F(TYPES_gradients, every_element_type_sums_the_slopes_of_its_components)
{
    EXPECT_EQ(SumSlopesOfTwoThreads<float>("float", GetStream()), ListExpectedSums(1));
    EXPECT_EQ(SumSlopesOfTwoThreads<Vec3>("vector<float, 3>", GetStream()), ListExpectedSums(3));
    EXPECT_EQ(
        SumSlopesOfTwoThreads<Mat33>("matrix<float, 3, 3>", GetStream()), ListExpectedSums(9)
    );
    EXPECT_EQ(
        SumSlopesOfTwoThreads<Quat>("chrono_compute::Quaternion<float>", GetStream()),
        ListExpectedSums(4)
    );
    EXPECT_EQ(
        SumSlopesOfTwoThreads<Transform>("chrono_compute::Transformation<float>", GetStream()),
        ListExpectedSums(7)
    );
    EXPECT_EQ(
        SumSlopesOfTwoThreads<SpatialVector>("chrono_compute::Vector<float, 6>", GetStream()),
        ListExpectedSums(6)
    );
}

TEST_F(TYPES_gradients, doubles_keep_their_precision)
{
    const double slope = 1.0 + 1e-12;
    const Array<double> value = Zeros<double>({1}, GetStream()).WithGrad(GetStream());
    const Array<double> copies =
        Zeros<double>({2}, GetStream()).WithGrad(Array<double>({slope, slope}, GetStream()));

    const Kernel spread = GetModule().GetKernel("Spread").Specialize({"double"});
    Launch(spread.GetBackward(), {2, 1, 1}, {value, copies}, GetStream());

    EXPECT_EQ(value.GetGrad()->List(GetStream()), std::vector<double>{2.0 * slope});
}

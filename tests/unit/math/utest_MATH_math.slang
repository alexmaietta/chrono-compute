// SPDX-License-Identifier: BSD-3-Clause

#include "chrono_compute/math/Decompositions.slang"
#include "chrono_compute/math/DoubleFloat.slang"
#include "chrono_compute/math/DoubleFloatExponentials.slang"
#include "chrono_compute/math/ErrorFunctions.slang"
#include "chrono_compute/math/Jet.slang"
#include "chrono_compute/math/Matrices.slang"
#include "chrono_compute/math/Rotations.slang"
#include "chrono_compute/math/Scalars.slang"
#include "chrono_compute/math/Vectors.slang"
#include "chrono_compute/runtime/types/ArrayView.h"

float FindLargestEntry(Mat33 m)
{
    Vec3 rows = max(max(abs(m[0]), abs(m[1])), abs(m[2]));
    return max(rows.x, max(rows.y, rows.z));
}

float MeasureSkewness(Mat33 rotation)
{
    static const Mat33 identity = Mat33(1, 0, 0, 0, 1, 0, 0, 0, 1);
    return FindLargestEntry(mul(transpose(rotation), rotation) - identity);
}

[shader("compute")]
[numthreads(1, 1, 1)]
void WrapIntegers(uniform ArrayView<Vec2i> pairs, uniform ArrayView<int> wrapped, uint3 thread: SV_DispatchThreadID)
{
    int row = int(thread.x);
    wrapped[row] = FloorMod(pairs[row].x, pairs[row].y);
}

[shader("compute")]
[numthreads(1, 1, 1)]
void EvaluateScalars(uniform ArrayView<float> inputs,
                     uniform ArrayView<float, 2> values,
                     uint3 thread: SV_DispatchThreadID)
{
    int row = int(thread.x);
    float x = inputs[row];
    values[row, 0] = Erf(x);
    values[row, 1] = Erfc(x);
    values[row, 2] = Cbrt(x);
    values[row, 3] = Erfinv(Erf(x));
    values[row, 4] = Erfcinv(Erfc(x));
}

[shader("compute")]
[numthreads(1, 1, 1)]
void MeasureFactors(uniform ArrayView<Mat33> matrices,
                    uniform ArrayView<float, 2> errors,
                    uint3 thread: SV_DispatchThreadID)
{
    int row = int(thread.x);
    Mat33 m = matrices[row];
    float scale = max(FindLargestEntry(m), 1e-30);

    let svd = Svd(m);
    errors[row, 0] = FindLargestEntry(mul(mul(svd.u, Diag(svd.sigma)), transpose(svd.v)) - m) / scale;
    errors[row, 1] = max(MeasureSkewness(svd.u), MeasureSkewness(svd.v));

    let qr = Qr(m);
    errors[row, 2] = FindLargestEntry(mul(qr.q, qr.r) - m) / scale;
    errors[row, 3] = MeasureSkewness(qr.q);

    Mat33 symmetric = 0.5 * (m + transpose(m));
    let eig = Eig(symmetric);
    errors[row, 4] = FindLargestEntry(mul(mul(eig.vectors, Diag(eig.values)), transpose(eig.vectors)) - symmetric) / scale;
    errors[row, 5] = MeasureSkewness(eig.vectors);
}

[shader("compute")]
[numthreads(1, 1, 1)]
void EvaluateMatrices(uniform ArrayView<Vec3> vectors, uniform ArrayView<Mat33> matrices)
{
    Mat33 columns = MatrixFromCols(vectors[0], vectors[1], vectors[2]);
    matrices[0] = columns;
    matrices[1] = mul(columns, Inverse(columns));
    matrices[2] = Inverse(Outer(vectors[0], vectors[1]));
    matrices[3] = Skew(vectors[0]);
    matrices[4] = Mat33(Vec3(Trace(columns), Ddot(columns, columns), 0), GetDiag(columns), Vec3(0));
}

[shader("compute")]
[numthreads(1, 1, 1)]
void EvaluateRotations(uniform ArrayView<Vec3> vectors, uniform ArrayView<Vec3> results)
{
    Vec3 a = normalize(vectors[0]);
    Vec3 b = normalize(vectors[1]);
    results[0] = QuatRotate(QuatBetweenVectors(a, b), a) - b;
    results[1] = QuatRotate(QuatBetweenVectors(a, -a), a) + a;

    Quat turn = QuatFromAxisAngle(a, -0.8f);
    results[2] = Vec3(QuatTwistAngle(a, turn), QuatTwistAngleSigned(a, turn), QuatTwistAngle(b, QuatFromAxisAngle(b, 0.5f)));

    Vec3 angles = Vec3(0.3f, -0.4f, 0.5f);
    results[3] = QuatToEuler(QuatFromEuler(angles, 2, 1, 0), 2, 1, 0) - angles;
}

[shader("compute")]
[numthreads(1, 1, 1)]
void EvaluateVectors(uniform ArrayView<Vec3> vectors, uniform ArrayView<float> results)
{
    Vec3 v = vectors[0];
    results[0] = float(Argmin(v));
    results[1] = float(Argmax(v));
    results[2] = NormL1(v);
    results[3] = NormHuber(v, 100.0f);
    results[4] = NormHuber(v, 1.0f);
}

J EvaluateEnergy<J : IJet>(J x[6])
{
    JetVec3<J> a = { x[0], x[1], x[2] };
    JetVec3<J> b = { x[3], x[4], x[5] };
    J stretch = Length(b - a) - 0.7f;
    J area = Length(Cross(a, b));

    J energy = stretch * stretch * stretch + Pow(area, 1.5f) + Log(area + 1.0f);
    energy = energy + Sin(x[0] * x[4]) + Exp(0.3f * x[1]) / (2.0f + x[2] * x[2]) + Atan2(x[3], x[5]);
    energy = energy + Cos(x[1]) * Tan(0.4f * x[2]) - Asin(0.5f * x[4]) * Acos(0.3f * x[0]);
    return energy + Abs(x[5]) * x[1] + Max(x[0], x[1]) * Min(x[3], x[4]);
}

J EvaluateAt<J : IJet>(SpatialVector point)
{
    J x[6];
    for (int axis = 0; axis < 6; ++axis)
        x[axis] = J.MakeVariable(point[axis], axis);
    return EvaluateEnergy<J>(x);
}

[shader("compute")]
[numthreads(1, 1, 1)]
void EvaluateJets(uniform ArrayView<SpatialVector> points,
                  uniform ArrayView<float> values,
                  uniform ArrayView<SpatialVector> gradients,
                  uniform ArrayView<SpatialMatrix> hessians,
                  uint3 thread: SV_DispatchThreadID)
{
    int row = int(thread.x);
    Jet<6> first = EvaluateAt<Jet<6>>(points[row]);
    Jet2<6> second = EvaluateAt<Jet2<6>>(points[row]);
    values[2 * row] = first.value;
    values[2 * row + 1] = second.value;
    gradients[2 * row] = first.gradient;
    gradients[2 * row + 1] = second.gradient;
    hessians[row] = second.hessian;
}

[shader("compute")]
[numthreads(32, 1, 1)]
void SplitSumsAndProducts(uniform ArrayView<Vec2> pairs,
                          uniform ArrayView<Vec4> parts,
                          uint3 thread: SV_DispatchThreadID)
{
    int row = int(thread.x);
    if (row >= pairs.shape[0])
        return;

    Vec2 pair = pairs[row];
    DoubleFloat sum = AddExactly(pair.x, pair.y);
    DoubleFloat product = MultiplyExactly(pair.x, pair.y);
    parts[row] = Vec4(sum.high, sum.low, product.high, product.low);
}

[shader("compute")]
[numthreads(32, 1, 1)]
void EvaluateDoubleFloats(uniform ArrayView<Vec4> points,
                          uniform ArrayView<Vec4, 2> values,
                          uint3 thread: SV_DispatchThreadID)
{
    int row = int(thread.x);
    if (row >= points.shape[0])
        return;

    DoubleFloat x = DoubleFloat(points[row].x, points[row].y);
    DoubleFloat y = DoubleFloat(points[row].z, points[row].w);
    DoubleFloat root = Sqrt(x);
    DoubleFloat angle = Atan2(y, x);
    SineCosine turn = SinCos(x);
    values[row, 0] = Vec4(root.high, root.low, angle.high, angle.low);
    values[row, 1] = Vec4(turn.sine.high, turn.sine.low, turn.cosine.high, turn.cosine.low);
}

[shader("compute")]
[numthreads(32, 1, 1)]
void EvaluateDoubleFloatExponentials(uniform ArrayView<DoubleFloat> inputs,
                                     uniform ArrayView<DoubleFloat, 2> values,
                                     uint3 thread: SV_DispatchThreadID)
{
    int row = int(thread.x);
    if (row >= inputs.shape[0])
        return;

    DoubleFloat x = inputs[row];
    values[row, 0] = Exp(x);
    values[row, 1] = Expm1(x);
    values[row, 2] = Log(x);
    values[row, 3] = Log1p(x);
    values[row, 4] = Sinh(x);
    values[row, 5] = Cosh(x);
    values[row, 6] = Tanh(x);
    values[row, 7] = Asinh(x);
    values[row, 8] = Atanh(x);
    values[row, 9] = Atan(x);
    values[row, 10] = Tan(x);
}

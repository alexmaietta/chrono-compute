// SPDX-License-Identifier: BSD-3-Clause

#pragma once

#include "chrono_compute/math/Matrices.slang"

namespace chrono_compute {

struct EigFactors<T : __BuiltinFloatingPointType, let N : int> : IDifferentiable
{
    typealias Differential = EigFactors<T, N>;

    matrix<T, N, N> vectors;
    vector<T, N> values;

    [Differentiable]
    static EigFactors<T, N> dzero()
    {
        return {matrix<T, N, N>(T(0.0)), vector<T, N>(T(0.0))};
    }

    [Differentiable]
    static EigFactors<T, N> dadd(EigFactors<T, N> a, EigFactors<T, N> b)
    {
        return {a.vectors + b.vectors, a.values + b.values};
    }
}

struct QrFactors<T : __BuiltinFloatingPointType, let N : int> : IDifferentiable
{
    typealias Differential = QrFactors<T, N>;

    matrix<T, N, N> q;
    matrix<T, N, N> r;

    [Differentiable]
    static QrFactors<T, N> dzero()
    {
        return {matrix<T, N, N>(T(0.0)), matrix<T, N, N>(T(0.0))};
    }

    [Differentiable]
    static QrFactors<T, N> dadd(QrFactors<T, N> a, QrFactors<T, N> b)
    {
        return {a.q + b.q, a.r + b.r};
    }
}

struct SvdFactors<T : __BuiltinFloatingPointType, let N : int> : IDifferentiable
{
    typealias Differential = SvdFactors<T, N>;

    matrix<T, N, N> u;
    vector<T, N> sigma;
    matrix<T, N, N> v;

    [Differentiable]
    static SvdFactors<T, N> dzero()
    {
        return {matrix<T, N, N>(T(0.0)), vector<T, N>(T(0.0)), matrix<T, N, N>(T(0.0))};
    }

    [Differentiable]
    static SvdFactors<T, N> dadd(SvdFactors<T, N> a, SvdFactors<T, N> b)
    {
        return {a.u + b.u, a.sigma + b.sigma, a.v + b.v};
    }
}

matrix<T, N, N> MakeIdentity<T : __BuiltinFloatingPointType, let N : int>()
{
    return Diag(vector<T, N>(T(1.0)));
}

matrix<T, N, N> MakePlaneRotation<T : __BuiltinFloatingPointType, let N : int>(int p, int q, T cosine, T sine)
{
    matrix<T, N, N> rotation = MakeIdentity<T, N>();
    rotation[p][p] = cosine;
    rotation[p][q] = sine;
    rotation[q][p] = -sine;
    rotation[q][q] = cosine;
    return rotation;
}

matrix<T, N, N> FindJacobiRotation<T : __BuiltinFloatingPointType, let N : int>(matrix<T, N, N> symmetric, int p, int q)
{
    T slope = (symmetric[q][q] - symmetric[p][p]) / (T(2.0) * symmetric[p][q]);
    T direction = slope >= T(0.0) ? T(1.0) : T(-1.0);
    T tangent = direction / (abs(slope) + sqrt(T(1.0) + slope * slope));
    T cosine = T(1.0) / sqrt(T(1.0) + tangent * tangent);
    return MakePlaneRotation<T, N>(p, q, cosine, tangent * cosine);
}

EigFactors<T, N> SortFactors<T : __BuiltinFloatingPointType, let N : int>(EigFactors<T, N> factors)
{
    vector<T, N> values = factors.values;
    matrix<T, N, N> columns = transpose(factors.vectors);
    [ForceUnroll]
    for (int p = 0; p < N - 1; ++p)
    {
        [ForceUnroll]
        for (int q = p + 1; q < N; ++q)
        {
            if (values[p] >= values[q])
                continue;

            T value = values[p];
            values[p] = values[q];
            values[q] = value;

            vector<T, N> column = columns[p];
            columns[p] = columns[q];
            columns[q] = -column;
        }
    }
    return {transpose(columns), values};
}

T FindLargestEntry<T : __BuiltinFloatingPointType, let N : int>(matrix<T, N, N> m)
{
    T largest = T(0.0);
    [ForceUnroll]
    for (int row = 0; row < N; ++row)
    {
        [ForceUnroll]
        for (int column = 0; column < N; ++column)
            largest = max(largest, abs(m[row][column]));
    }
    return largest;
}

matrix<T, N, N> InvertGaps<T : __BuiltinFloatingPointType, let N : int>(vector<T, N> values)
{
    static const T tolerance = sizeof(T) == sizeof(double) ? T(0x1p-50) : T(0x1p-21);
    T smallest_gap = tolerance * dot(abs(values), vector<T, N>(T(1.0)));

    matrix<T, N, N> inverted;
    [ForceUnroll]
    for (int row = 0; row < N; ++row)
    {
        [ForceUnroll]
        for (int column = 0; column < N; ++column)
        {
            T gap = values[column] - values[row];
            inverted[row][column] = abs(gap) > smallest_gap ? T(1.0) / gap : T(0.0);
        }
    }
    return inverted;
}

matrix<T, N, N> MakeStrictLowerMask<T : __BuiltinFloatingPointType, let N : int>()
{
    matrix<T, N, N> mask;
    [ForceUnroll]
    for (int row = 0; row < N; ++row)
    {
        [ForceUnroll]
        for (int column = 0; column < N; ++column)
            mask[row][column] = column < row ? T(1.0) : T(0.0);
    }
    return mask;
}

[Differentiable]
EigFactors<T, N> FindEigChange<T : __BuiltinFloatingPointType, let N : int>(no_diff EigFactors<T, N> factors, matrix<T, N, N> change)
{
    matrix<T, N, N> vectors = factors.vectors;
    matrix<T, N, N> turned = mul(transpose(vectors), mul(change, vectors));
    matrix<T, N, N> slopes = T(0.5) * (turned + transpose(turned));
    return {mul(vectors, no_diff InvertGaps(factors.values) * slopes), GetDiag(slopes)};
}

DifferentialPair<EigFactors<T, N>> EigForward<T : __BuiltinFloatingPointType, let N : int>(DifferentialPair<matrix<T, N, N>> symmetric)
{
    EigFactors<T, N> factors = Eig(symmetric.p);
    return diffPair(factors, FindEigChange(factors, symmetric.d));
}

void EigBackward<T : __BuiltinFloatingPointType, let N : int>(inout DifferentialPair<matrix<T, N, N>> symmetric, EigFactors<T, N> slopes)
{
    DifferentialPair<matrix<T, N, N>> change = diffPair(symmetric.p, matrix<T, N, N>(T(0.0)));
    bwd_diff(FindEigChange<T, N>)(Eig(symmetric.p), change, slopes);
    symmetric = diffPair(symmetric.p, change.d);
}

[ForwardDerivative(EigForward)]
[BackwardDerivative(EigBackward)]
EigFactors<T, N> Eig<T : __BuiltinFloatingPointType, let N : int>(matrix<T, N, N> symmetric)
{
    static const int sweep_count = 8;
    matrix<T, N, N> reduced = symmetric;
    matrix<T, N, N> vectors = MakeIdentity<T, N>();
    for (int sweep = 0; sweep < sweep_count; ++sweep)
    {
        [ForceUnroll]
        for (int p = 0; p < N - 1; ++p)
        {
            [ForceUnroll]
            for (int q = p + 1; q < N; ++q)
            {
                if (reduced[p][q] == T(0.0))
                    continue;

                matrix<T, N, N> rotation = FindJacobiRotation(reduced, p, q);
                reduced = mul(transpose(rotation), mul(reduced, rotation));
                reduced[p][q] = T(0.0);
                reduced[q][p] = T(0.0);
                vectors = mul(vectors, rotation);
            }
        }
    }
    return SortFactors<T, N>({vectors, GetDiag(reduced)});
}

[Differentiable]
QrFactors<T, N> FindQrChange<T : __BuiltinFloatingPointType, let N : int>(no_diff QrFactors<T, N> factors, matrix<T, N, N> change)
{
    matrix<T, N, N> inverse = no_diff InvertUpperTriangle(factors.r);
    matrix<T, N, N> turned = mul(transpose(factors.q), mul(change, inverse));
    matrix<T, N, N> lower = (no_diff MakeStrictLowerMask<T, N>()) * turned;
    matrix<T, N, N> spin = lower - transpose(lower);
    return {mul(factors.q, spin), mul(turned - spin, factors.r)};
}

DifferentialPair<QrFactors<T, N>> QrForward<T : __BuiltinFloatingPointType, let N : int>(DifferentialPair<matrix<T, N, N>> m)
{
    QrFactors<T, N> factors = Qr(m.p);
    return diffPair(factors, FindQrChange(factors, m.d));
}

void QrBackward<T : __BuiltinFloatingPointType, let N : int>(inout DifferentialPair<matrix<T, N, N>> m, QrFactors<T, N> slopes)
{
    DifferentialPair<matrix<T, N, N>> change = diffPair(m.p, matrix<T, N, N>(T(0.0)));
    bwd_diff(FindQrChange<T, N>)(Qr(m.p), change, slopes);
    m = diffPair(m.p, change.d);
}

[ForwardDerivative(QrForward)]
[BackwardDerivative(QrBackward)]
QrFactors<T, N> Qr<T : __BuiltinFloatingPointType, let N : int>(matrix<T, N, N> m)
{
    T scale = FindLargestEntry(m);
    if (scale == T(0.0))
        return {MakeIdentity<T, N>(), m};

    matrix<T, N, N> turned = MakeIdentity<T, N>();
    matrix<T, N, N> r = m / scale;
    [ForceUnroll]
    for (int column = 0; column < N - 1; ++column)
    {
        [ForceUnroll]
        for (int row = column + 1; row < N; ++row)
        {
            T size = length(vector<T, 2>(r[column][column], r[row][column]));
            if (size == T(0.0))
                continue;

            T cosine = r[column][column] / size;
            T sine = r[row][column] / size;
            matrix<T, N, N> rotation = MakePlaneRotation<T, N>(column, row, cosine, sine);
            r = mul(rotation, r);
            r[row][column] = T(0.0);
            turned = mul(rotation, turned);
        }
    }
    return {transpose(turned), scale * r};
}

matrix<T, N, N> InvertUpperTriangle<T : __BuiltinFloatingPointType, let N : int>(matrix<T, N, N> r)
{
    matrix<T, N, N> inverse = matrix<T, N, N>(T(0.0));
    [ForceUnroll]
    for (int column = 0; column < N; ++column)
    {
        [ForceUnroll]
        for (int row = N - 1; row >= 0; --row)
        {
            T rest = row == column ? T(1.0) : T(0.0);
            [ForceUnroll]
            for (int i = row + 1; i < N; ++i)
                rest -= r[row][i] * inverse[i][column];
            inverse[row][column] = r[row][row] == T(0.0) ? T(0.0) : rest / r[row][row];
        }
    }
    return inverse;
}

[Differentiable]
SvdFactors<T, N> FindSvdChange<T : __BuiltinFloatingPointType, let N : int>(no_diff SvdFactors<T, N> factors, matrix<T, N, N> change)
{
    matrix<T, N, N> stretch = no_diff Diag(factors.sigma);
    matrix<T, N, N> inverse_gaps = no_diff InvertGaps(factors.sigma * factors.sigma);
    matrix<T, N, N> turned = mul(transpose(factors.u), mul(change, factors.v));
    matrix<T, N, N> flipped = transpose(turned);

    matrix<T, N, N> u_spin = inverse_gaps * (mul(turned, stretch) + mul(stretch, flipped));
    matrix<T, N, N> v_spin = inverse_gaps * (mul(stretch, turned) + mul(flipped, stretch));
    return {mul(factors.u, u_spin), GetDiag(turned), mul(factors.v, v_spin)};
}

DifferentialPair<SvdFactors<T, N>> SvdForward<T : __BuiltinFloatingPointType, let N : int>(DifferentialPair<matrix<T, N, N>> m)
{
    SvdFactors<T, N> factors = Svd(m.p);
    return diffPair(factors, FindSvdChange(factors, m.d));
}

void SvdBackward<T : __BuiltinFloatingPointType, let N : int>(inout DifferentialPair<matrix<T, N, N>> m, SvdFactors<T, N> slopes)
{
    DifferentialPair<matrix<T, N, N>> change = diffPair(m.p, matrix<T, N, N>(T(0.0)));
    bwd_diff(FindSvdChange<T, N>)(Svd(m.p), change, slopes);
    m = diffPair(m.p, change.d);
}

[ForwardDerivative(SvdForward)]
[BackwardDerivative(SvdBackward)]
SvdFactors<T, N> Svd<T : __BuiltinFloatingPointType, let N : int>(matrix<T, N, N> m)
{
    T scale = FindLargestEntry(m);
    if (scale == T(0.0))
        return {MakeIdentity<T, N>(), vector<T, N>(T(0.0)), MakeIdentity<T, N>()};

    matrix<T, N, N> scaled = m / scale;
    matrix<T, N, N> v = Eig(mul(transpose(scaled), scaled)).vectors;
    QrFactors<T, N> stretched = Qr(mul(scaled, v));
    return {stretched.q, scale * GetDiag(stretched.r), v};
}

}  // namespace chrono_compute

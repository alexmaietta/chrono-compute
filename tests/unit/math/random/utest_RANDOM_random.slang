// SPDX-License-Identifier: BSD-3-Clause

#include "RandomTestTypes.h"
#include "chrono_compute/math/random/Distributions.slang"
#include "chrono_compute/math/random/Hash.slang"
#include "chrono_compute/math/random/Random.slang"
#include "chrono_compute/math/random/Warps.slang"
#include "chrono_compute/runtime/types/ArrayView.h"

static const uint not_a_number_bits = 0x7FC00000u;
static const uint infinity_bits = 0x7F800000u;

struct DrawSettings {
    DrawKind kind;
    float parameter;
    Vec2 float_bounds;
    Vec2i int_bounds;

    uint Draw(inout RandState state)
    {
        switch (kind)
        {
        case DrawKind::Bits:
            return RandU(state);
        case DrawKind::Unit:
            return asuint(RandF(state));
        case DrawKind::FloatRange:
            return asuint(RandF(state, float_bounds.x, float_bounds.y));
        case DrawKind::UintRange:
            return RandU(state, uint(int_bounds.x), uint(int_bounds.y));
        case DrawKind::IntRange:
            return uint(RandI(state, int_bounds.x, int_bounds.y));
        case DrawKind::Bernoulli:
            return RandBernoulli(state, parameter) ? 1u : 0u;
        case DrawKind::Normal:
            return asuint(RandN(state));
        case DrawKind::Exponential:
            return asuint(RandExponential(state, parameter));
        default:
            return Poisson(state, parameter);
        }
    }
}

[shader("compute")]
[numthreads(1, 1, 1)]
void JoinWords(uniform uint seed, uniform ArrayView<uint64_t> joined)
{
    RandState wide = RandInit(seed);
    RandState narrow = RandInit(seed);
    joined[0] = RandU64(wide);
    uint64_t high = RandU(narrow);
    joined[1] = high << 32 | uint64_t(RandU(narrow));
    joined[2] = RandU64(wide);
}

[shader("compute")]
[numthreads(64, 1, 1)]
void DrawStreams(uniform uint key_low,
                 uniform uint key_high,
                 uniform uint first_stream,
                 uniform DrawKind kind,
                 uniform float parameter,
                 uniform Vec2 float_bounds,
                 uniform Vec2i int_bounds,
                 uniform ArrayView<uint, 2> words,
                 uint3 thread: SV_DispatchThreadID)
{
    int stream = int(thread.x);
    if (stream >= words.shape[0])
        return;

    DrawSettings settings = { kind, parameter, float_bounds, int_bounds };
    RandState state = RandInit(uint2(key_low, key_high), uint3(first_stream + uint(stream), 0u, 0u));
    for (int draw = 0; draw < words.shape[1]; ++draw)
        words[stream, draw] = settings.Draw(state);
}

[shader("compute")]
[numthreads(64, 1, 1)]
void DrawSeededBits(uniform uint seed, uniform ArrayView<uint, 2> words, uint3 thread: SV_DispatchThreadID)
{
    int offset = int(thread.x);
    if (offset >= words.shape[0])
        return;

    RandState state = RandInit(seed, uint(offset));
    for (int draw = 0; draw < words.shape[1]; ++draw)
        words[offset, draw] = RandU(state);
}

[shader("compute")]
[numthreads(1, 1, 1)]
void DrawEdgeCases(uniform ArrayView<uint> words)
{
    float not_a_number = asfloat(not_a_number_bits);
    float infinity = asfloat(infinity_bits);

    RandState state = RandInit(0u);
    words[0] = asuint(RandF(state, 2.0, 2.0));
    words[1] = uint(RandI(state, 4, 3));
    words[2] = RandU(state, 5u, 5u);
    words[3] = Poisson(state, 0.0);
    words[4] = Poisson(state, not_a_number);
    words[5] = Poisson(state, -1.0);
    words[6] = Poisson(state, 1.0e-30);
    words[7] = Poisson(state, infinity);
    words[8] = RandBernoulli(state, 0.0) ? 1u : 0u;
    words[9] = RandBernoulli(state, 1.0) ? 1u : 0u;
}

[shader("compute")]
[numthreads(64, 1, 1)]
void ApplyPhilox(uniform ArrayView<uint, 2> inputs, uniform ArrayView<uint, 2> blocks, uint3 thread: SV_DispatchThreadID)
{
    int row = int(thread.x);
    if (row >= inputs.shape[0])
        return;

    uint4 counter = uint4(inputs[row, 0], inputs[row, 1], inputs[row, 2], inputs[row, 3]);
    uint2 key = uint2(inputs[row, 4], inputs[row, 5]);
    uint4 block = Philox4x32(counter, key);
    blocks[row, 0] = block.x;
    blocks[row, 1] = block.y;
    blocks[row, 2] = block.z;
    blocks[row, 3] = block.w;
}

[shader("compute")]
[numthreads(1, 1, 1)]
void HashKnownValues(uniform ArrayView<uint> words)
{
    uint3 hash3 = HashPcg(uint3(1u, 2u, 3u));
    uint4 hash4 = HashPcg(uint4(1u, 2u, 3u, 4u));
    words[0] = HashPcg(1u);
    words[1] = CombineHashes(1u, 2u);
    words[2] = hash3.x;
    words[3] = hash3.y;
    words[4] = hash3.z;
    words[5] = hash4.x;
    words[6] = hash4.y;
    words[7] = hash4.z;
    words[8] = hash4.w;
}

[shader("compute")]
[numthreads(64, 1, 1)]
void InvertCdf(uniform ArrayView<float> cdf,
               uniform ArrayView<float> levels,
               uniform ArrayView<int> samples,
               uint3 thread: SV_DispatchThreadID)
{
    int row = int(thread.x);
    if (row >= levels.shape[0])
        return;
    samples[row] = SampleCdf(cdf, levels[row]);
}

WarpMeasures MeasureEdges(WarpMeasures measures, Vec2 turn)
{
    static const float inner = 0.3;
    static const float outer = 0.7;
    static const float almost_zero = 1e-9;

    Vec3 rim = Vec3(turn, rand_largest_below_one);
    WarpMeasures edges = measures;
    edges.edge_disk_pdf = EvalUnitDiskPdf(SampleUnitDisk(Vec2(rand_largest_below_one, turn.y)));
    edges.inner_ring_pdf = EvalRingPdf(SampleRing(Vec2(almost_zero, turn.y), inner, outer), inner, outer);
    edges.outer_ring_pdf = EvalRingPdf(SampleRing(Vec2(rand_largest_below_one, turn.y), inner, outer), inner, outer);
    edges.edge_sphere_pdf = EvalUnitSpherePdf(SampleUnitSphere(rim));
    edges.edge_hemisphere_pdf = EvalUnitHemispherePdf(SampleUnitHemisphere(rim));
    return edges;
}

[shader("compute")]
[numthreads(64, 1, 1)]
void WarpPoints(uniform uint seed, uniform ArrayView<WarpMeasures> measures, uint3 thread: SV_DispatchThreadID)
{
    int row = int(thread.x);
    if (row >= measures.shape[0])
        return;

    RandState state = RandInit(seed, uint(row));
    Vec2 triangle = SampleTriangle(state);

    WarpMeasures found;
    found.disk_radius = length(SampleUnitDisk(state));
    found.unit_ring_radius = length(SampleUnitRing(state));
    found.ring_radius = length(SampleRing(state, 1.0, 2.0));
    found.sphere_surface_radius = length(SampleUnitSphereSurface(state));
    found.sphere_radius = length(SampleUnitSphere(state));
    found.hemisphere_surface_pdf = EvalUnitHemisphereSurfacePdf(SampleUnitHemisphereSurface(state));
    found.cosine_hemisphere_pdf = EvalCosineHemispherePdf(SampleCosineHemisphere(state));
    found.hemisphere_height = SampleUnitHemisphere(state).z;
    found.square_pdf = EvalUnitSquarePdf(SampleUnitSquare(state));
    found.cube_pdf = EvalUnitCubePdf(SampleUnitCube(state));
    found.smallest_triangle_weight = min(min(triangle.x, triangle.y), 1.0 - triangle.x - triangle.y);
    measures[row] = MeasureEdges(found, RandF2(state));
}

[shader("compute")]
[numthreads(1, 1, 1)]
void EvaluatePdfs(uniform ArrayView<float> pdfs)
{
    static const float inner = 0.3;
    static const float outer = 0.7;
    float not_a_number = asfloat(not_a_number_bits);

    pdfs[0] = EvalUnitDiskPdf(Vec2(1.001, 0.0));
    pdfs[1] = EvalUnitSpherePdf(Vec3(0.0, 1.001, 0.0));
    pdfs[2] = EvalRingPdf(Vec2(0.299, 0.0), inner, outer);
    pdfs[3] = EvalRingPdf(Vec2(0.0, 0.701), inner, outer);
    pdfs[4] = EvalUnitSquarePdf(Vec2(0.0, not_a_number));
    pdfs[5] = EvalUnitCubePdf(Vec3(0.0, not_a_number, 0.0));
    pdfs[6] = EvalUnitCubePdf(Vec3(0.0, 0.0, not_a_number));
    pdfs[7] = EvalTrianglePdf(Vec3(0.0), Vec3(2.0, 0.0, 0.0), Vec3(0.0, 2.0, 0.0));
}

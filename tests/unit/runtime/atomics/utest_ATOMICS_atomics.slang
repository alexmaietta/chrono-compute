// SPDX-License-Identifier: BSD-3-Clause

#include "chrono_compute/runtime/atomics/Atomics.slang"
#include "chrono_compute/runtime/types/Matrix.h"

[shader("compute")]
[numthreads(64, 1, 1)]
void UpdateIntegers(uniform ArrayView<int> ints,
                    uniform ArrayView<uint> bits,
                    uniform ArrayView<int64_t> longs,
                    uniform ArrayView<uint64_t> wide_bits,
                    uniform ArrayView<int> olds,
                    uniform int thread_count,
                    uint3 thread: SV_DispatchThreadID)
{
    int i = int(thread.x);
    if (i >= thread_count)
        return;

    olds[i] = AtomicAdd(ints, 0, 1);
    AtomicSub(ints, 1, 2);
    AtomicMin(ints, 2, i - 100);
    AtomicMax(ints, 3, i);

    uint bit = 1u << (i % 32);
    AtomicOr(bits, 0, bit);
    AtomicAnd(bits, 1, ~bit);
    AtomicXor(bits, 2, bit);

    AtomicAdd(longs, 0, int64_t(1) << 33);
    AtomicMin(longs, 1, -(int64_t(i) << 40));
    AtomicXor(wide_bits, 0, uint64_t(1) << (i % 64));
}

[shader("compute")]
[numthreads(64, 1, 1)]
void UpdateFloats(uniform ArrayView<float> floats,
                  uniform ArrayView<double> doubles,
                  uniform int thread_count,
                  uint3 thread: SV_DispatchThreadID)
{
    int i = int(thread.x);
    if (i >= thread_count)
        return;

    AtomicAdd(floats, 0, 0.5);
    AtomicSub(floats, 1, 0.25);
    AtomicMin(floats, 2, float(i) - 10.5);
    AtomicMax(floats, 3, float(i) * 2.0);

    AtomicAdd(doubles, 0, 0.25);
    AtomicSub(doubles, 1, 0.5);
    AtomicMin(doubles, 2, double(i) - 3.25);
    AtomicMax(doubles, 3, double(i) * 4.0);
}

[shader("compute")]
[numthreads(64, 1, 1)]
void ExchangeValues(uniform ArrayView<int> counter,
                    uniform ArrayView<float> float_counter,
                    uniform ArrayView<int> slot,
                    uniform ArrayView<int> taken,
                    uniform int thread_count,
                    uint3 thread: SV_DispatchThreadID)
{
    int i = int(thread.x);
    if (i >= thread_count)
        return;

    int seen = counter[0];
    while (true)
    {
        int found = AtomicCas(counter, 0, seen, seen + 1);
        if (found == seen)
            break;
        seen = found;
    }

    float float_seen = float_counter[0];
    while (true)
    {
        float found = AtomicCas(float_counter, 0, float_seen, float_seen + 1.0);
        if (found == float_seen)
            break;
        float_seen = found;
    }

    taken[i] = AtomicExch(slot, 0, i + 1);
}

[shader("compute")]
[numthreads(64, 1, 1)]
void UpdateComposites(uniform ArrayView<Vec3, 2> vectors,
                      uniform ArrayView<Vec2i, 3> int_vectors,
                      uniform ArrayView<Mat33> matrices,
                      uniform ArrayView<Quat> rotations,
                      uniform ArrayView<Transform, 4> poses,
                      uniform ArrayView<Vec3> first_vectors,
                      uniform int thread_count,
                      uint3 thread: SV_DispatchThreadID)
{
    int i = int(thread.x);
    if (i >= thread_count)
        return;

    first_vectors[i] = AtomicAdd(vectors, 1, 2, Vec3(1.0, 2.0, 4.0));
    AtomicMax(int_vectors, 0, 1, 1, Vec2i(i, -i));
    AtomicAdd(matrices, 0, Mat33(1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0));
    AtomicAdd(rotations, 0, Quat(1.0, 0.0, 0.0, 0.5));
    Transform pose = Transform(Vec3(float(i), 0.0, -float(i)), Quat(0.0, 0.0, 0.0, 1.0));
    AtomicMin(poses, 0, 1, 0, 1, pose);
}

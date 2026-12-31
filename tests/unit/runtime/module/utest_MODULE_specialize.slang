// SPDX-License-Identifier: BSD-3-Clause

#include "chrono_compute/runtime/types/ArrayView.h"

interface IScale
{
    static float Apply(float value);
}

struct Identity : IScale
{
    static float Apply(float value)
    {
        return value;
    }
}

struct Doubling : IScale
{
    static float Apply(float value)
    {
        return 2.0 * value;
    }
}

interface IOffset
{
    static float Add(float value);
}

struct NoOffset : IOffset
{
    static float Add(float value)
    {
        return value;
    }
}

struct UnitOffset : IOffset
{
    static float Add(float value)
    {
        return value + 1.0;
    }
}

[shader("compute")]
[numthreads(64, 1, 1)]
void ScaleValues<Scale : IScale, Offset : IOffset>(uniform ArrayView<float> values,
                                                    uint3 thread: SV_DispatchThreadID)
{
    int index = int(thread.x);
    if (index >= values.shape[0])
        return;

    values[index] = Offset.Add(Scale.Apply(values[index]));
}

[shader("compute")]
[numthreads(64, 1, 1)]
void NegateValues(uniform ArrayView<float> values, uint3 thread: SV_DispatchThreadID)
{
    int index = int(thread.x);
    if (index >= values.shape[0])
        return;

    values[index] = -values[index];
}

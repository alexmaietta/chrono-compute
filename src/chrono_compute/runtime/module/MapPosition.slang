// SPDX-License-Identifier: BSD-3-Clause

#pragma once

int CountMapElements<let N : int>(int shape[N])
{
    int count = 1;
    [ForceUnroll]
    for (int axis = 0; axis < N; ++axis)
        count *= shape[axis];
    return count;
}

int[N] FindMapPosition<let N : int>(int shape[N], int element)
{
    int position[N];
    [ForceUnroll]
    for (int axis = N - 1; axis >= 0; --axis)
    {
        position[axis] = element % shape[axis];
        element /= shape[axis];
    }
    return position;
}

int[K] BroadcastPosition<let N : int, let K : int>(int position[N], int shape[K])
{
    int broadcast[K];
    [ForceUnroll]
    for (int axis = 0; axis < K; ++axis)
        broadcast[axis] = min(position[N - K + axis], shape[axis] - 1);
    return broadcast;
}

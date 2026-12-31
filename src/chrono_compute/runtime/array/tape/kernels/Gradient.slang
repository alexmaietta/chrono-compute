// SPDX-License-Identifier: BSD-3-Clause

#include "chrono_compute/runtime/array/tape/kernels/Gradient.h"

void AddGradients<T : __BuiltinFloatingPointType>(GradientSum sum, uint thread)
{
    int element_count = CountItems(sum.items) * sum.elements_per_item;
    for (int element = int(thread); element < element_count; element += sum.thread_count)
    {
        Ptr<T> target = Ptr<T>(LocateElement(sum.target, element));
        Ptr<T> source = Ptr<T>(LocateElement(sum.source, element));

        for (int component = 0; component < sum.component_count; ++component)
            target[component] = target[component] + source[component];
    }
}

void AddScaledGradients<T : __BuiltinFloatingPointType>(GradientSum sum,
                                                        ElementLayout factors,
                                                        uint thread)
{
    int element_count = CountItems(sum.items) * sum.elements_per_item;
    for (int element = int(thread); element < element_count; element += sum.thread_count)
    {
        Ptr<T> target = Ptr<T>(LocateElement(sum.target, element));
        Ptr<T> factor = Ptr<T>(LocateElement(factors, element));
        T scale = *Ptr<T>(LocateElement(sum.source, element));

        for (int component = 0; component < sum.component_count; ++component)
            target[component] = target[component] + scale * factor[component];
    }
}

[shader("compute")]
[numthreads(256, 1, 1)]
void AddFloatGradients(uniform GradientSum sum, uint3 thread: SV_DispatchThreadID)
{
    AddGradients<float>(sum, thread.x);
}

[shader("compute")]
[numthreads(256, 1, 1)]
void AddDoubleGradients(uniform GradientSum sum, uint3 thread: SV_DispatchThreadID)
{
    AddGradients<double>(sum, thread.x);
}

[shader("compute")]
[numthreads(256, 1, 1)]
void AddScaledFloatGradients(uniform GradientSum sum,
                             uniform ElementLayout factors,
                             uint3 thread: SV_DispatchThreadID)
{
    AddScaledGradients<float>(sum, factors, thread.x);
}

[shader("compute")]
[numthreads(256, 1, 1)]
void AddScaledDoubleGradients(uniform GradientSum sum,
                              uniform ElementLayout factors,
                              uint3 thread: SV_DispatchThreadID)
{
    AddScaledGradients<double>(sum, factors, thread.x);
}

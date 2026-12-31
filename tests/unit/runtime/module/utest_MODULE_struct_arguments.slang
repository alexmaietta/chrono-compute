// SPDX-License-Identifier: BSD-3-Clause

#include "LayerStack.h"

[Differentiable]
[shader("compute")]
[numthreads(1, 1, 1)]
void SumLayers(uniform module_test::LayerStack stack, uint3 thread: SV_DispatchThreadID)
{
    int item = int(thread.x);
    module_test::Layer cover = stack.covers[0];
    module_test::Layer varnish = *stack.varnish;
    float base_value = stack.base.factor * stack.base.values[item] + stack.base.bias;
    float cover_value = cover.factor * cover.values[item] + cover.bias;
    float varnish_value = varnish.factor * varnish.values[item] + varnish.bias;
    float offset = stack.offsets[0][item] + stack.offsets[1][item];
    stack.sums[item] = base_value + cover_value + varnish_value + offset;
}

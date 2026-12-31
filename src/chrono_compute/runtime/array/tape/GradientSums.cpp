// SPDX-License-Identifier: BSD-3-Clause

#include "chrono_compute/runtime/array/tape/GradientSums.h"

#include "Gradient_kernels.h"
#include "chrono_compute/runtime/device/TypedKernel.h"
#include "chrono_compute/runtime/utils/LimitItems.h"

namespace chrono_compute {

namespace {

GradientSum DescribeSum(const GradientFlow& flow, const Stream& stream)
{
    GradientSum sum = {};
    sum.target = DescribeElements(flow.target);
    sum.source = DescribeElements(flow.source);
    sum.component_count = flow.target.GetDtype().GetComponentCount();
    sum.elements_per_item = flow.elements_per_item;
    sum.items = utils::LimitItems(
        flow.item_count, static_cast<size_t>(flow.element_count / flow.elements_per_item), stream
    );
    sum.thread_count = LimitThreadCount(AddFloatGradients.code, flow.element_count);
    return sum;
}

}  // namespace

void AddGradient(const GradientFlow& flow, const Stream& stream)
{
    const GradientSum sum = DescribeSum(flow, stream);
    if (flow.target.GetDtype().scalar_type == ScalarType::Float64)
        Launch(AddDoubleGradients, sum.thread_count, {sum}, stream);
    else
        Launch(AddFloatGradients, sum.thread_count, {sum}, stream);
}

void AddScaledGradient(const GradientFlow& flow, const AnyArray& factors, const Stream& stream)
{
    const GradientSum sum = DescribeSum(flow, stream);
    const ElementLayout layout = DescribeElements(factors);
    if (flow.target.GetDtype().scalar_type == ScalarType::Float64)
        Launch(AddScaledDoubleGradients, sum.thread_count, {sum, layout}, stream);
    else
        Launch(AddScaledFloatGradients, sum.thread_count, {sum, layout}, stream);
}

}  // namespace chrono_compute

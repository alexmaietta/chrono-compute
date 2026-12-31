// SPDX-License-Identifier: BSD-3-Clause

#include "chrono_compute/autodiff/optim/Parameters.h"

#include <cstddef>
#include <cstdint>

#include "chrono_compute/runtime/array/tape/TapeRecording.h"
#include "chrono_compute/runtime/core/Error.h"
#include "chrono_compute/runtime/device/TypedKernel.h"

namespace chrono_compute::optim {

void RequireParameters(const std::vector<AnyArray>& parameters, const Stream& stream)
{
    if (parameters.empty())
        throw ArgumentError("An optimizer needs at least one parameter array");

    for (const AnyArray& array : parameters)
    {
        RequireSameDevice(stream.GetDevice(), array.GetDevice());

        if (!array.GetDtype().IsDifferentiable())
            throw ArgumentError(
                "Optimizers change float32 or float64 elements, not {}", array.GetDtype().GetName()
            );
    }
}

void RequireStep(
    const std::vector<AnyArray>& parameters,
    const std::vector<AnyArray>& grads,
    const Stream& stream
)
{
    if (IsTapeActive())
        throw ArgumentError(
            "An optimizer step overwrites its parameters, take it after the tape stops recording"
        );
    if (grads.size() != parameters.size())
        throw ArgumentError(
            "An optimizer of {} parameter arrays got {} gradients", parameters.size(), grads.size()
        );

    for (size_t index = 0; index < grads.size(); ++index)
    {
        RequireSameDevice(stream.GetDevice(), grads[index].GetDevice());

        const bool matches = grads[index].GetDtype() == parameters[index].GetDtype() &&
                             grads[index].GetShape() == parameters[index].GetShape();
        if (!matches)
            throw ArgumentError(
                "Gradient {} needs the dtype and shape of its parameter array", index
            );
    }
}

std::vector<AnyArray> ListGrads(const std::vector<AnyArray>& parameters)
{
    std::vector<AnyArray> grads;
    for (size_t index = 0; index < parameters.size(); ++index)
    {
        if (!parameters[index].RequiresGrad())
            throw ArgumentError("Parameter array {} has no gradient, pass one to the step", index);

        grads.push_back(*parameters[index].GetGrad());
    }
    return grads;
}

std::vector<AnyArray> CreateZeroState(const std::vector<AnyArray>& parameters, const Stream& stream)
{
    std::vector<AnyArray> state;
    for (const AnyArray& array : parameters)
        state.push_back(ZerosLike(array.Detach(), stream));
    return state;
}

ParameterUpdate DescribeUpdate(
    const AnyArray& parameters,
    const AnyArray& grads,
    const KernelCode& code
)
{
    ParameterUpdate update = {};
    update.parameters = DescribeElements(parameters);
    update.grads = DescribeElements(grads);
    update.component_count = parameters.GetDtype().GetComponentCount();
    update.element_count = static_cast<int32_t>(parameters.GetSize());
    update.thread_count = LimitThreadCount(code, update.element_count);
    return update;
}

std::array<uint32_t, 3> CoverElements(const ParameterUpdate& update)
{
    return {static_cast<uint32_t>(update.thread_count), 1, 1};
}

}  // namespace chrono_compute::optim

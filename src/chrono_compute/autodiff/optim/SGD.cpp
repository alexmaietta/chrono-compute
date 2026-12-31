// SPDX-License-Identifier: BSD-3-Clause

#include "chrono_compute/autodiff/optim/SGD.h"

#include <cstddef>
#include <cstdint>
#include <utility>

#include "Optimizers_kernels.h"
#include "chrono_compute/autodiff/optim/Parameters.h"
#include "chrono_compute/runtime/array/Array.h"
#include "chrono_compute/runtime/core/Error.h"
#include "chrono_compute/runtime/device/TypedKernel.h"

namespace chrono_compute::optim {

namespace {

void RequireValidOptions(const SGDOptions& options)
{
    if (options.momentum < 0.0)
        throw ArgumentError("SGD needs a momentum of at least 0, not {}", options.momentum);

    const bool can_look_ahead = options.momentum != 0.0 && options.dampening == 0.0;
    if (options.nesterov && !can_look_ahead)
        throw ArgumentError("Nesterov steps need a momentum and no dampening");
}

DescentRule DescribeDescent(const SGDOptions& options)
{
    return {static_cast<float>(options.learning_rate), static_cast<float>(options.weight_decay)};
}

MomentumRule DescribeMomentum(const SGDOptions& options, const AnyArray& grad_share)
{
    MomentumRule rule = {};
    rule.grad_share = grad_share.GetPtr();
    rule.momentum = static_cast<float>(options.momentum);
    rule.grad_step = options.nesterov ? 1.0f : 0.0f;
    rule.velocity_step = options.nesterov ? rule.momentum : 1.0f;
    return rule;
}

}  // namespace

SGD::SGD(std::vector<AnyArray> parameters, const Stream& stream, const SGDOptions& options)
    : m_parameters(std::move(parameters)),
      m_grad_share(Ones<float, 1>({1}, stream)),
      m_options(options)
{
    RequireParameters(m_parameters, stream);
    RequireValidOptions(options);
    if (options.momentum != 0.0)
        m_velocities = CreateZeroState(m_parameters, stream);
}

const std::vector<AnyArray>& SGD::GetParameters() const
{
    return m_parameters;
}

double SGD::GetLearningRate() const
{
    return m_options.learning_rate;
}

void SGD::SetLearningRate(double learning_rate)
{
    m_options.learning_rate = learning_rate;
}

void SGD::Step(const Stream& stream)
{
    Step(ListGrads(m_parameters), stream);
}

void SGD::Step(const std::vector<AnyArray>& grads, const Stream& stream)
{
    RequireStep(m_parameters, grads, stream);

    if (m_velocities.empty())
        Descend(grads, stream);
    else
        DescendWithMomentum(grads, stream);
}

void SGD::Reset(const Stream& stream)
{
    const float whole_grad = 1.0f;
    m_grad_share.Fill(&whole_grad, stream);

    for (const AnyArray& velocities : m_velocities)
        velocities.Zero(stream);
}

void SGD::Descend(const std::vector<AnyArray>& grads, const Stream& stream) const
{
    const DescentRule rule = DescribeDescent(m_options);
    for (size_t index = 0; index < grads.size(); ++index)
    {
        const ParameterUpdate update =
            DescribeUpdate(m_parameters[index], grads[index], StepFloatDescent.code);

        if (m_parameters[index].GetDtype().scalar_type == ScalarType::Float64)
            Launch(StepDoubleDescent, CoverElements(update), {rule, update}, stream);
        else
            Launch(StepFloatDescent, CoverElements(update), {rule, update}, stream);
    }
}

void SGD::DescendWithMomentum(const std::vector<AnyArray>& grads, const Stream& stream) const
{
    const DescentRule rule = DescribeDescent(m_options);
    const MomentumRule momentum = DescribeMomentum(m_options, m_grad_share);
    for (size_t index = 0; index < grads.size(); ++index)
    {
        const ParameterUpdate update =
            DescribeUpdate(m_parameters[index], grads[index], StepFloatMomentum.code);
        const uint64_t velocities = m_velocities[index].GetPtr();

        if (m_parameters[index].GetDtype().scalar_type == ScalarType::Float64)
            Launch(
                StepDoubleMomentum,
                CoverElements(update),
                {rule, update, momentum, velocities},
                stream
            );
        else
            Launch(
                StepFloatMomentum,
                CoverElements(update),
                {rule, update, momentum, velocities},
                stream
            );
    }

    const float later_share = static_cast<float>(1.0 - m_options.dampening);
    m_grad_share.Fill(&later_share, stream);
}

}  // namespace chrono_compute::optim

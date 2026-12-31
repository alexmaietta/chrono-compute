// SPDX-License-Identifier: BSD-3-Clause

#include "chrono_compute/autodiff/optim/Adam.h"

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

constexpr int32_t weight_count = sizeof(AdamWeights) / sizeof(float);

void RequireValidOptions(const AdamOptions& options)
{
    const bool has_valid_decays = options.mean_decay >= 0.0 && options.mean_decay < 1.0 &&
                                  options.square_decay >= 0.0 && options.square_decay < 1.0;
    if (!has_valid_decays)
        throw ArgumentError(
            "Adam needs decays from 0 up to but not including 1, not {} and {}",
            options.mean_decay,
            options.square_decay
        );

    if (options.epsilon < 0.0)
        throw ArgumentError("Adam needs an epsilon of at least 0, not {}", options.epsilon);
}

AdamRule DescribeRule(const AdamOptions& options, const AnyArray& weights)
{
    AdamRule rule = {};
    rule.weights = weights.GetPtr();
    rule.learning_rate = static_cast<float>(options.learning_rate);
    rule.mean_blend = static_cast<float>(1.0 - options.mean_decay);
    rule.square_blend = static_cast<float>(1.0 - options.square_decay);
    rule.epsilon = static_cast<float>(options.epsilon);
    return rule;
}

}  // namespace

Adam::Adam(std::vector<AnyArray> parameters, const Stream& stream, const AdamOptions& options)
    : m_parameters(std::move(parameters)),
      m_weights(Zeros<float, 1>({weight_count}, stream)),
      m_options(options)
{
    RequireParameters(m_parameters, stream);
    RequireValidOptions(options);
    m_means = CreateZeroState(m_parameters, stream);
    m_squares = CreateZeroState(m_parameters, stream);
}

const std::vector<AnyArray>& Adam::GetParameters() const
{
    return m_parameters;
}

double Adam::GetLearningRate() const
{
    return m_options.learning_rate;
}

void Adam::SetLearningRate(double learning_rate)
{
    m_options.learning_rate = learning_rate;
}

void Adam::Step(const Stream& stream)
{
    Step(ListGrads(m_parameters), stream);
}

void Adam::Step(const std::vector<AnyArray>& grads, const Stream& stream)
{
    RequireStep(m_parameters, grads, stream);

    const AdamRule rule = DescribeRule(m_options, m_weights);
    Launch(AdvanceAdamWeights, {1, 1, 1}, {rule}, stream);

    for (size_t index = 0; index < grads.size(); ++index)
    {
        const ParameterUpdate update =
            DescribeUpdate(m_parameters[index], grads[index], StepFloatAdam.code);
        const AdamMoments moments = {m_means[index].GetPtr(), m_squares[index].GetPtr()};

        if (m_parameters[index].GetDtype().scalar_type == ScalarType::Float64)
            Launch(StepDoubleAdam, CoverElements(update), {update, rule, moments}, stream);
        else
            Launch(StepFloatAdam, CoverElements(update), {update, rule, moments}, stream);
    }
}

void Adam::Reset(const Stream& stream)
{
    m_weights.Zero(stream);
    for (size_t index = 0; index < m_parameters.size(); ++index)
    {
        m_means[index].Zero(stream);
        m_squares[index].Zero(stream);
    }
}

}  // namespace chrono_compute::optim

// SPDX-License-Identifier: BSD-3-Clause

#include "chrono_compute/autodiff/optim/kernels/Optimizers.h"

using namespace chrono_compute::optim;

void StepAdam<T : __BuiltinFloatingPointType>(ParameterUpdate update,
                                              AdamRule rule,
                                              AdamMoments moments,
                                              uint thread)
{
    AdamWeights weights = *Ptr<AdamWeights>(rule.weights);

    for (int element = int(thread); element < update.element_count; element += update.thread_count)
    {
        Ptr<T> parameters = Ptr<T>(LocateElement(update.parameters, element));
        Ptr<T> grads = Ptr<T>(LocateElement(update.grads, element));
        Ptr<T> means = Ptr<T>(moments.means) + element * update.component_count;
        Ptr<T> squares = Ptr<T>(moments.squares) + element * update.component_count;

        for (int component = 0; component < update.component_count; ++component)
        {
            T grad = grads[component];
            T mean = means[component] + T(rule.mean_blend) * (grad - means[component]);
            T square =
                squares[component] + T(rule.square_blend) * (grad * grad - squares[component]);

            means[component] = mean;
            squares[component] = square;

            T direction = mean / T(weights.mean);
            T spread = sqrt(square / T(weights.square)) + T(rule.epsilon);
            parameters[component] =
                parameters[component] - T(rule.learning_rate) * direction / spread;
        }
    }
}

void StepDescent<T : __BuiltinFloatingPointType>(DescentRule rule,
                                                 ParameterUpdate update,
                                                 uint thread)
{
    for (int element = int(thread); element < update.element_count; element += update.thread_count)
    {
        Ptr<T> parameters = Ptr<T>(LocateElement(update.parameters, element));
        Ptr<T> grads = Ptr<T>(LocateElement(update.grads, element));

        for (int component = 0; component < update.component_count; ++component)
        {
            T parameter = parameters[component];
            T grad = grads[component] + T(rule.weight_decay) * parameter;

            parameters[component] = parameter - T(rule.learning_rate) * grad;
        }
    }
}

void StepMomentum<T : __BuiltinFloatingPointType>(DescentRule rule,
                                                  ParameterUpdate update,
                                                  MomentumRule momentum,
                                                  uint64_t velocity_address,
                                                  uint thread)
{
    T grad_share = T(*Ptr<float>(momentum.grad_share));

    for (int element = int(thread); element < update.element_count; element += update.thread_count)
    {
        Ptr<T> parameters = Ptr<T>(LocateElement(update.parameters, element));
        Ptr<T> grads = Ptr<T>(LocateElement(update.grads, element));
        Ptr<T> velocities = Ptr<T>(velocity_address) + element * update.component_count;

        for (int component = 0; component < update.component_count; ++component)
        {
            T parameter = parameters[component];
            T grad = grads[component] + T(rule.weight_decay) * parameter;

            T velocity = T(momentum.momentum) * velocities[component] + grad_share * grad;
            velocities[component] = velocity;

            T step = T(momentum.grad_step) * grad + T(momentum.velocity_step) * velocity;
            parameters[component] = parameter - T(rule.learning_rate) * step;
        }
    }
}

[shader("compute")]
[numthreads(1, 1, 1)]
void AdvanceAdamWeights(uniform AdamRule rule)
{
    Ptr<AdamWeights> weights = Ptr<AdamWeights>(rule.weights);
    weights->mean += rule.mean_blend * (1.0f - weights->mean);
    weights->square += rule.square_blend * (1.0f - weights->square);
}

[shader("compute")]
[numthreads(256, 1, 1)]
void StepFloatAdam(uniform ParameterUpdate update,
                   uniform AdamRule rule,
                   uniform AdamMoments moments,
                   uint3 thread: SV_DispatchThreadID)
{
    StepAdam<float>(update, rule, moments, thread.x);
}

[shader("compute")]
[numthreads(256, 1, 1)]
void StepDoubleAdam(uniform ParameterUpdate update,
                    uniform AdamRule rule,
                    uniform AdamMoments moments,
                    uint3 thread: SV_DispatchThreadID)
{
    StepAdam<double>(update, rule, moments, thread.x);
}

[shader("compute")]
[numthreads(256, 1, 1)]
void StepFloatDescent(uniform DescentRule rule,
                      uniform ParameterUpdate update,
                      uint3 thread: SV_DispatchThreadID)
{
    StepDescent<float>(rule, update, thread.x);
}

[shader("compute")]
[numthreads(256, 1, 1)]
void StepDoubleDescent(uniform DescentRule rule,
                       uniform ParameterUpdate update,
                       uint3 thread: SV_DispatchThreadID)
{
    StepDescent<double>(rule, update, thread.x);
}

[shader("compute")]
[numthreads(256, 1, 1)]
void StepFloatMomentum(uniform DescentRule rule,
                       uniform ParameterUpdate update,
                       uniform MomentumRule momentum,
                       uniform uint64_t velocities,
                       uint3 thread: SV_DispatchThreadID)
{
    StepMomentum<float>(rule, update, momentum, velocities, thread.x);
}

[shader("compute")]
[numthreads(256, 1, 1)]
void StepDoubleMomentum(uniform DescentRule rule,
                        uniform ParameterUpdate update,
                        uniform MomentumRule momentum,
                        uniform uint64_t velocities,
                        uint3 thread: SV_DispatchThreadID)
{
    StepMomentum<double>(rule, update, momentum, velocities, thread.x);
}

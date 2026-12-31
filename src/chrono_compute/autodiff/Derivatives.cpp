// SPDX-License-Identifier: BSD-3-Clause

#include "chrono_compute/autodiff/Derivatives.h"

#include <algorithm>
#include <functional>

#include "chrono_compute/runtime/array/Array.h"
#include "chrono_compute/runtime/core/Error.h"

namespace chrono_compute::autodiff {

namespace {

AnyArray ViewScalars(const AnyArray& array)
{
    const DataType scalar = {array.GetDtype().scalar_type};
    return array.Detach().Flatten().View(scalar).Flatten();
}

std::vector<AnyArray> CloneArrays(const std::vector<AnyArray>& arrays, const Stream& stream)
{
    std::vector<AnyArray> clones;
    for (const AnyArray& array : arrays)
        clones.push_back(Clone(array, stream));
    return clones;
}

}  // namespace

size_t CountScalars(const AnyArray& array)
{
    return array.GetSize() * static_cast<size_t>(array.GetDtype().GetComponentCount());
}

Scalars ReadScalars(const AnyArray& array, const Stream& stream)
{
    const AnyArray scalars = ViewScalars(array.Contiguous(stream));
    if (scalars.GetDtype() == dtype_for<double>)
        return Array<double>(scalars).List(stream);

    const std::vector<float> values = Array<float>(scalars).List(stream);
    return Scalars(values.begin(), values.end());
}

void WriteScalars(const AnyArray& array, size_t offset, const Scalars& values, const Stream& stream)
{
    const AnyArray scalars = ViewScalars(array);
    if (scalars.GetDtype() == dtype_for<double>)
    {
        scalars.Write(offset, values.data(), values.size(), stream);
        return;
    }

    std::vector<float> narrow(values.size());
    std::transform(values.begin(), values.end(), narrow.begin(), [](double value) {
        return static_cast<float>(value);
    });
    scalars.Write(offset, narrow.data(), narrow.size(), stream);
}

void RequireInputGradients(const std::vector<AnyArray>& inputs)
{
    if (std::none_of(inputs.begin(), inputs.end(), std::mem_fn(&AnyArray::RequiresGrad)))
        throw ArgumentError("Differentiating a function needs an input with a gradient");
}

RecordedFunction::RecordedFunction(
    const ArrayFunction& function,
    const std::vector<AnyArray>& inputs,
    const Stream& stream
)
    : m_stream(stream),
      m_inputs(CloneArrays(inputs, stream)),
      m_outputs(Record(function))
{
    RequireOutputGradients();
}

const std::vector<AnyArray>& RecordedFunction::GetOutputs() const
{
    return m_outputs;
}

std::vector<std::optional<AnyArray>> RecordedFunction::Differentiate(
    size_t output,
    size_t output_scalar
) const
{
    m_tape.Zero();
    for (const AnyArray& input : m_inputs)
    {
        if (input.RequiresGrad())
            input.GetGrad()->Zero(m_stream);
    }

    std::vector<TapeSeed> seeds;
    for (const AnyArray& array : m_outputs)
        seeds.push_back({array, ZerosLike(array, m_stream)});
    WriteScalars(seeds[output].grad, output_scalar, {1.0}, m_stream);
    m_tape.Backward(seeds);

    std::vector<std::optional<AnyArray>> gradients;
    for (const AnyArray& input : m_inputs)
        gradients.push_back(input.GetGrad());
    return gradients;
}

std::vector<AnyArray> RecordedFunction::Record(const ArrayFunction& function)
{
    const ScopedTape recording(m_tape);
    return function(m_inputs);
}

void RecordedFunction::RequireOutputGradients() const
{
    const bool has_gradients =
        std::all_of(m_outputs.begin(), m_outputs.end(), std::mem_fn(&AnyArray::RequiresGrad));
    if (m_outputs.empty() || !has_gradients)
        throw ArgumentError("Differentiating a function needs outputs that all have a gradient");
}

FiniteDifferences::FiniteDifferences(
    const ArrayFunction& function,
    const std::vector<AnyArray>& inputs,
    const Stream& stream,
    std::optional<double> step
)
    : m_function(function),
      m_inputs(inputs),
      m_stream(stream),
      m_step(step)
{
    for (const AnyArray& input : inputs)
        m_input_scalars.push_back(input.RequiresGrad() ? ReadScalars(input, stream) : Scalars{});
}

std::vector<Scalars> FiniteDifferences::Estimate(size_t input, size_t input_scalar) const
{
    const double value = m_input_scalars[input][input_scalar];
    const double step = ChooseStep(input);
    const std::vector<Scalars> far_before = Evaluate(input, input_scalar, value - 2.0 * step);
    const std::vector<Scalars> before = Evaluate(input, input_scalar, value - step);
    const std::vector<Scalars> after = Evaluate(input, input_scalar, value + step);
    const std::vector<Scalars> far_after = Evaluate(input, input_scalar, value + 2.0 * step);

    std::vector<Scalars> derivatives = after;
    for (size_t output = 0; output < derivatives.size(); ++output)
    {
        for (size_t scalar = 0; scalar < derivatives[output].size(); ++scalar)
        {
            const double near_difference = after[output][scalar] - before[output][scalar];
            const double far_difference = far_after[output][scalar] - far_before[output][scalar];
            derivatives[output][scalar] = (8.0 * near_difference - far_difference) / (12.0 * step);
        }
    }
    return derivatives;
}

std::vector<Scalars> FiniteDifferences::Evaluate(
    size_t input,
    size_t input_scalar,
    double value
) const
{
    const std::vector<AnyArray> moved = CloneArrays(m_inputs, m_stream);
    WriteScalars(moved[input], input_scalar, {value}, m_stream);

    std::vector<Scalars> values;
    for (const AnyArray& output : m_function(moved))
        values.push_back(ReadScalars(output, m_stream));
    return values;
}

double FiniteDifferences::ChooseStep(size_t input) const
{
    constexpr double float_step = 1e-2;
    constexpr double double_step = 1e-3;
    const bool is_double = m_inputs[input].GetDtype().scalar_type == ScalarType::Float64;
    return m_step.value_or(is_double ? double_step : float_step);
}

}  // namespace chrono_compute::autodiff

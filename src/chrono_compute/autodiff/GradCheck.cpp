// SPDX-License-Identifier: BSD-3-Clause

#include "chrono_compute/autodiff/GradCheck.h"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <optional>
#include <string>

#include "chrono_compute/autodiff/Derivatives.h"
#include "chrono_compute/runtime/array/tape/TapeRecording.h"

namespace chrono_compute::autodiff {

namespace {

struct Derivative {
    size_t input;
    size_t input_scalar;
    size_t output;
    size_t output_scalar;
};

class DerivativeChecker {
  public:
    DerivativeChecker(
        const ArrayFunction& function,
        const std::vector<AnyArray>& inputs,
        const Stream& stream,
        const GradCheckOptions& options
    )
        : m_inputs(inputs),
          m_stream(stream),
          m_options(options),
          m_recorded(function, inputs, stream),
          m_differences(function, inputs, stream, options.step)
    {
    }

    void Check()
    {
        const std::vector<AnyArray>& outputs = m_recorded.GetOutputs();
        for (size_t output = 0; output < outputs.size(); ++output)
        {
            for (size_t scalar = 0; scalar < CountScalars(outputs[output]); ++scalar)
                m_gradients.push_back(ReadGradients(output, scalar));
        }

        for (size_t input = 0; input < m_inputs.size(); ++input)
        {
            if (m_inputs[input].RequiresGrad())
                CheckInput(input);
        }
    }

    void RequireMatches() const
    {
        if (m_mismatch_count != 0)
            throw GradientError(
                "{} of {} derivatives differ from finite differences, the first is {}",
                m_mismatch_count,
                m_derivative_count,
                m_first_mismatch
            );
    }

  private:
    std::vector<Scalars> ReadGradients(size_t output, size_t output_scalar) const
    {
        std::vector<Scalars> gradients;
        for (const std::optional<AnyArray>& gradient :
             m_recorded.Differentiate(output, output_scalar))
            gradients.push_back(gradient ? ReadScalars(*gradient, m_stream) : Scalars{});
        return gradients;
    }

    void CheckInput(size_t input)
    {
        for (size_t scalar = 0; scalar < CountScalars(m_inputs[input]); ++scalar)
        {
            const std::vector<Scalars> expected = m_differences.Estimate(input, scalar);

            size_t row = 0;
            for (size_t output = 0; output < expected.size(); ++output)
            {
                for (size_t index = 0; index < expected[output].size(); ++index)
                    Compare(
                        {input, scalar, output, index},
                        m_gradients[row++][input][scalar],
                        expected[output][index]
                    );
            }
        }
    }

    void Compare(const Derivative& derivative, double gradient, double expected)
    {
        ++m_derivative_count;

        const double tolerance =
            m_options.absolute_tolerance + m_options.relative_tolerance * std::abs(expected);
        if (std::abs(gradient - expected) <= tolerance)
            return;

        if (m_mismatch_count++ == 0)
            m_first_mismatch = FormatText(
                "{} instead of {} for scalar {} of output {} by scalar {} of input {}",
                gradient,
                expected,
                derivative.output_scalar,
                derivative.output,
                derivative.input_scalar,
                derivative.input
            );
    }

    const std::vector<AnyArray>& m_inputs;
    const Stream& m_stream;
    const GradCheckOptions& m_options;
    RecordedFunction m_recorded;
    FiniteDifferences m_differences;
    std::vector<std::vector<Scalars>> m_gradients;
    size_t m_derivative_count = 0;
    size_t m_mismatch_count = 0;
    std::string m_first_mismatch;
};

struct DistinctArrays {
    std::vector<AnyArray> arrays;
    std::vector<size_t> slots;
};

bool IsSameView(const AnyArray& first, const AnyArray& second)
{
    return first.GetPtr() == second.GetPtr() && first.GetDtype() == second.GetDtype() &&
           first.GetShape() == second.GetShape() && first.GetStrides() == second.GetStrides();
}

DistinctArrays FindDistinct(const std::vector<AnyArray>& arrays)
{
    DistinctArrays distinct;
    for (const AnyArray& array : arrays)
    {
        const auto found = std::find_if(
            distinct.arrays.begin(), distinct.arrays.end(), [&](const AnyArray& known) {
                return IsSameView(known, array);
            }
        );
        distinct.slots.push_back(static_cast<size_t>(found - distinct.arrays.begin()));
        if (found == distinct.arrays.end())
            distinct.arrays.push_back(array);
    }
    return distinct;
}

void CheckLaunch(
    const RecordedLaunch& launch,
    const Stream& stream,
    const GradCheckOptions& options
)
{
    const DistinctArrays distinct = FindDistinct(launch.arrays);
    const ArrayFunction launch_in_place = [&](const std::vector<AnyArray>& arrays) {
        std::vector<AnyArray> arguments;
        for (const size_t slot : distinct.slots)
            arguments.push_back(arrays[slot]);
        launch.relaunch(arguments, stream);
        return arrays;
    };

    try
    {
        GradCheck(launch_in_place, distinct.arrays, stream, options);
    }
    catch (const GradientError& error)
    {
        throw GradientError("{} has wrong gradients, {}", launch.kernel, error.what());
    }
}

}  // namespace

void GradCheck(
    const ArrayFunction& function,
    const std::vector<AnyArray>& inputs,
    const Stream& stream,
    const GradCheckOptions& options
)
{
    RequireInputGradients(inputs);

    DerivativeChecker checker(function, inputs, stream, options);
    checker.Check();
    checker.RequireMatches();
}

void GradCheckTape(const Tape& tape, const GradCheckOptions& options)
{
    if (IsTapeActive())
        throw ArgumentError("End the recording of the active tape before checking a tape");

    for (const TapeStep& step : ListSteps(tape))
    {
        if (step.launch && !step.launch->arrays.empty())
            CheckLaunch(*step.launch, step.stream, options);
    }
}

}  // namespace chrono_compute::autodiff

// SPDX-License-Identifier: BSD-3-Clause

#pragma once

#include <cstddef>
#include <optional>
#include <vector>

#include "chrono_compute/autodiff/GradCheck.h"
#include "chrono_compute/runtime/array/AnyArray.h"
#include "chrono_compute/runtime/array/tape/Tape.h"
#include "chrono_compute/runtime/device/Stream.h"

namespace chrono_compute::autodiff {

using Scalars = std::vector<double>;

size_t CountScalars(const AnyArray& array);
Scalars ReadScalars(const AnyArray& array, const Stream& stream);
void WriteScalars(
    const AnyArray& array,
    size_t offset,
    const Scalars& values,
    const Stream& stream
);

void RequireInputGradients(const std::vector<AnyArray>& inputs);

class RecordedFunction {
  public:
    RecordedFunction(
        const ArrayFunction& function,
        const std::vector<AnyArray>& inputs,
        const Stream& stream
    );

    const std::vector<AnyArray>& GetOutputs() const;
    std::vector<std::optional<AnyArray>> Differentiate(size_t output, size_t output_scalar) const;

  private:
    std::vector<AnyArray> Record(const ArrayFunction& function);
    void RequireOutputGradients() const;

    Stream m_stream;
    Tape m_tape;
    std::vector<AnyArray> m_inputs;
    std::vector<AnyArray> m_outputs;
};

class FiniteDifferences {
  public:
    FiniteDifferences(
        const ArrayFunction& function,
        const std::vector<AnyArray>& inputs,
        const Stream& stream,
        std::optional<double> step
    );

    std::vector<Scalars> Estimate(size_t input, size_t input_scalar) const;

  private:
    std::vector<Scalars> Evaluate(size_t input, size_t input_scalar, double value) const;
    double ChooseStep(size_t input) const;

    const ArrayFunction& m_function;
    const std::vector<AnyArray>& m_inputs;
    Stream m_stream;
    std::optional<double> m_step;
    std::vector<Scalars> m_input_scalars;
};

}  // namespace chrono_compute::autodiff

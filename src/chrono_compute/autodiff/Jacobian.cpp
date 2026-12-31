// SPDX-License-Identifier: BSD-3-Clause

#include "chrono_compute/autodiff/Jacobian.h"

#include <cstdint>

#include "chrono_compute/autodiff/Derivatives.h"

namespace chrono_compute::autodiff {

namespace {

AnyArray CreateDerivatives(const AnyArray& input, size_t output_scalar_count, const Stream& stream)
{
    const std::vector<int32_t> shape = {
        static_cast<int32_t>(output_scalar_count), static_cast<int32_t>(input.GetSize())
    };
    return Empty(shape, input.GetDtype(), stream.GetDevice());
}

void CopyRow(const AnyArray& matrix, size_t row, const AnyArray& values, const Stream& stream)
{
    Copy(matrix.Flatten(), values.Contiguous(stream).Flatten(), stream, row * values.GetSize());
}

}  // namespace

std::vector<JacobianBlock> Jacobian(
    const ArrayFunction& function,
    const std::vector<AnyArray>& inputs,
    const Stream& stream
)
{
    RequireInputGradients(inputs);
    const RecordedFunction recorded(function, inputs, stream);

    std::vector<JacobianBlock> blocks;
    for (size_t output = 0; output < recorded.GetOutputs().size(); ++output)
    {
        const size_t row_count = CountScalars(recorded.GetOutputs()[output]);
        const size_t first_block = blocks.size();
        for (size_t input = 0; input < inputs.size(); ++input)
        {
            if (inputs[input].RequiresGrad())
                blocks.push_back(
                    {input, output, CreateDerivatives(inputs[input], row_count, stream)}
                );
        }

        for (size_t row = 0; row < row_count; ++row)
        {
            const std::vector<std::optional<AnyArray>> gradients =
                recorded.Differentiate(output, row);
            for (size_t block = first_block; block < blocks.size(); ++block)
                CopyRow(blocks[block].derivatives, row, *gradients[blocks[block].input], stream);
        }
    }
    return blocks;
}

std::vector<JacobianBlock> JacobianFd(
    const ArrayFunction& function,
    const std::vector<AnyArray>& inputs,
    const Stream& stream,
    std::optional<double> step
)
{
    RequireInputGradients(inputs);
    const FiniteDifferences differences(function, inputs, stream, step);

    std::vector<JacobianBlock> blocks;
    for (size_t input = 0; input < inputs.size(); ++input)
    {
        if (!inputs[input].RequiresGrad())
            continue;

        const size_t column_count = CountScalars(inputs[input]);
        std::vector<Scalars> matrices;
        for (size_t column = 0; column < column_count; ++column)
        {
            const std::vector<Scalars> derivatives = differences.Estimate(input, column);
            matrices.resize(derivatives.size());
            for (size_t output = 0; output < derivatives.size(); ++output)
            {
                matrices[output].resize(derivatives[output].size() * column_count);
                for (size_t row = 0; row < derivatives[output].size(); ++row)
                    matrices[output][row * column_count + column] = derivatives[output][row];
            }
        }

        for (size_t output = 0; output < matrices.size(); ++output)
        {
            const size_t row_count = matrices[output].size() / column_count;
            const AnyArray derivatives = CreateDerivatives(inputs[input], row_count, stream);
            WriteScalars(derivatives, 0, matrices[output], stream);
            blocks.push_back({input, output, derivatives});
        }
    }
    return blocks;
}

}  // namespace chrono_compute::autodiff

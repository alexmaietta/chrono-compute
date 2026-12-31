// SPDX-License-Identifier: BSD-3-Clause

#include <cstdint>
#include <optional>
#include <variant>
#include <vector>

#include <nanobind/nanobind.h>
#include <nanobind/stl/function.h>
#include <nanobind/stl/optional.h>
#include <nanobind/stl/variant.h>
#include <nanobind/stl/vector.h>

#include "array/tape.h"
#include "bindings.h"
#include "chrono_compute/autodiff/Checkpoint.h"
#include "chrono_compute/autodiff/GradCheck.h"
#include "chrono_compute/autodiff/Jacobian.h"

namespace chrono_compute::python {

namespace nb = nanobind;
using namespace nb::literals;

namespace {

using FunctionResult = std::variant<AnyArray, std::vector<AnyArray>>;

autodiff::ArrayFunction WrapFunction(const nb::callable& function)
{
    return [function](const std::vector<AnyArray>& arrays) {
        FunctionResult result = nb::cast<FunctionResult>(function(*nb::tuple(nb::cast(arrays))));
        if (const AnyArray* array = std::get_if<AnyArray>(&result))
            return std::vector<AnyArray>{*array};
        return std::get<std::vector<AnyArray>>(result);
    };
}

using JacobianBlocks = nb::typed<nb::dict, nb::typed<nb::tuple, int, int>, AnyArray>;

JacobianBlocks ToDict(const std::vector<autodiff::JacobianBlock>& blocks)
{
    nb::dict derivatives;
    for (const autodiff::JacobianBlock& block : blocks)
        derivatives[nb::make_tuple(block.input, block.output)] = nb::cast(block.derivatives);
    return nb::borrow<JacobianBlocks>(derivatives);
}

bool CheckGradients(
    const nb::callable& function,
    const std::vector<AnyArray>& inputs,
    std::optional<double> eps,
    double atol,
    double rtol,
    const std::optional<Stream>& stream
)
{
    autodiff::GradCheck(
        WrapFunction(function), inputs, ChooseStream(stream, inputs), {eps, atol, rtol}
    );
    return true;
}

std::vector<AnyArray> RunCheckpointed(
    const nb::callable& step,
    const std::vector<AnyArray>& states,
    int32_t step_count,
    std::optional<int32_t> interval,
    const std::optional<Stream>& stream
)
{
    const auto call =
        [step](
            int32_t index, const std::vector<AnyArray>& current, const std::vector<AnyArray>& next
        ) { step(index, current, next); };
    return autodiff::RunCheckpointed(
        call, states, step_count, ChooseStream(stream, states), {interval}
    );
}

}  // namespace

void BindAutodiff(nb::module_& module)
{
    const autodiff::GradCheckOptions defaults;

    nb::module_ autodiff = module.def_submodule("_autodiff");
    nb::exception<autodiff::GradientError>(autodiff, "GradientError", module.attr("Error").ptr());

    autodiff.def(
        "gradcheck",
        &CheckGradients,
        "function"_a,
        "inputs"_a,
        "eps"_a = nb::none(),
        "atol"_a = defaults.absolute_tolerance,
        "rtol"_a = defaults.relative_tolerance,
        "stream"_a = nb::none(),
        nb::sig(
            "def gradcheck(function: collections.abc.Callable[..., "
            "chrono_compute._chrono_compute.array | "
            "collections.abc.Sequence[chrono_compute._chrono_compute.array]], "
            "inputs: collections.abc.Sequence[chrono_compute._chrono_compute.array], "
            "eps: float | None = None, atol: float = 0.001, rtol: float = 0.01, "
            "stream: chrono_compute._chrono_compute.Stream | None = None) -> bool"
        )
    );

    autodiff.def(
        "gradcheck_tape",
        [](const RecordableTape& recordable, std::optional<double> eps, double atol, double rtol) {
            autodiff::GradCheckTape(recordable.tape, {eps, atol, rtol});
            return true;
        },
        "tape"_a,
        "eps"_a = nb::none(),
        "atol"_a = defaults.absolute_tolerance,
        "rtol"_a = defaults.relative_tolerance
    );
    autodiff.def(
        "jacobian",
        [](const nb::callable& function,
           const std::vector<AnyArray>& inputs,
           const std::optional<Stream>& stream) {
            return ToDict(
                autodiff::Jacobian(WrapFunction(function), inputs, ChooseStream(stream, inputs))
            );
        },
        "function"_a,
        "inputs"_a,
        "stream"_a = nb::none(),
        nb::sig(
            "def jacobian(function: collections.abc.Callable[..., "
            "chrono_compute._chrono_compute.array | "
            "collections.abc.Sequence[chrono_compute._chrono_compute.array]], "
            "inputs: collections.abc.Sequence[chrono_compute._chrono_compute.array], "
            "stream: chrono_compute._chrono_compute.Stream | None = None) "
            "-> dict[tuple[int, int], chrono_compute._chrono_compute.array]"
        )
    );
    autodiff.def(
        "jacobian_fd",
        [](const nb::callable& function,
           const std::vector<AnyArray>& inputs,
           std::optional<double> eps,
           const std::optional<Stream>& stream) {
            return ToDict(
                autodiff::JacobianFd(
                    WrapFunction(function), inputs, ChooseStream(stream, inputs), eps
                )
            );
        },
        "function"_a,
        "inputs"_a,
        "eps"_a = nb::none(),
        "stream"_a = nb::none(),
        nb::sig(
            "def jacobian_fd(function: collections.abc.Callable[..., "
            "chrono_compute._chrono_compute.array | "
            "collections.abc.Sequence[chrono_compute._chrono_compute.array]], "
            "inputs: collections.abc.Sequence[chrono_compute._chrono_compute.array], "
            "eps: float | None = None, "
            "stream: chrono_compute._chrono_compute.Stream | None = None) "
            "-> dict[tuple[int, int], chrono_compute._chrono_compute.array]"
        )
    );

    autodiff.def(
        "run_checkpointed",
        &RunCheckpointed,
        "step"_a,
        "states"_a,
        "step_count"_a,
        "interval"_a = nb::none(),
        "stream"_a = nb::none(),
        nb::sig(
            "def run_checkpointed(step: collections.abc.Callable[[int, "
            "list[chrono_compute._chrono_compute.array], "
            "list[chrono_compute._chrono_compute.array]], object], "
            "states: collections.abc.Sequence[chrono_compute._chrono_compute.array], "
            "step_count: int, interval: int | None = None, "
            "stream: chrono_compute._chrono_compute.Stream | None = None) "
            "-> list[chrono_compute._chrono_compute.array]"
        )
    );
}

}  // namespace chrono_compute::python

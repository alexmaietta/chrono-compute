// SPDX-License-Identifier: BSD-3-Clause

#include "array/tape.h"

#include <functional>
#include <optional>
#include <vector>

#include <nanobind/nanobind.h>
#include <nanobind/stl/function.h>
#include <nanobind/stl/optional.h>
#include <nanobind/stl/vector.h>

#include "bindings.h"
#include "chrono_compute/runtime/core/Error.h"

namespace chrono_compute::python {

namespace nb = nanobind;
using namespace nb::literals;

namespace {

using SeedArguments = nb::typed<nb::dict, AnyArray, AnyArray>;

std::vector<TapeSeed> ToSeeds(const SeedArguments& grads)
{
    std::vector<TapeSeed> seeds;
    for (const auto& [array, grad] : grads)
        seeds.push_back({nb::cast<AnyArray>(array), nb::cast<AnyArray>(grad)});
    return seeds;
}

void PlayBackward(
    const RecordableTape& recordable,
    const std::optional<AnyArray>& loss,
    const std::optional<SeedArguments>& grads
)
{
    if (loss.has_value() == grads.has_value())
        throw ArgumentError("The backward pass starts from either a loss or grads");

    if (loss)
        recordable.tape.Backward(*loss);
    else
        recordable.tape.Backward(ToSeeds(*grads));
}

}  // namespace

void BindTape(nb::module_& module)
{
    nb::exception<OverwriteError>(module, "OverwriteError", module.attr("Error").ptr());

    nb::class_<RecordableTape>(module, "Tape")
        .def(nb::init<bool>(), "check_overwrites"_a = false)
        .def(
            "__enter__",
            [](RecordableTape& recordable) -> RecordableTape& {
                recordable.scope.emplace(recordable.tape);
                return recordable;
            },
            nb::rv_policy::reference
        )
        .def(
            "__exit__",
            [](RecordableTape& recordable, nb::handle, nb::handle, nb::handle) {
                recordable.scope.reset();
            },
            "exc_type"_a.none(),
            "exc_value"_a.none(),
            "traceback"_a.none()
        )
        .def("backward", &PlayBackward, "loss"_a = nb::none(), "grads"_a = nb::none())
        .def(
            "record_func",
            [](RecordableTape& recordable,
               std::function<void()> backward,
               std::vector<AnyArray> arrays,
               const std::optional<Stream>& stream) {
                const Stream chosen = ChooseStream(stream, arrays);
                recordable.tape.RecordFunc(std::move(backward), std::move(arrays), chosen);
            },
            "backward"_a,
            "arrays"_a,
            "stream"_a = nb::none()
        )
        .def("zero", [](const RecordableTape& recordable) { recordable.tape.Zero(); })
        .def("reset", [](RecordableTape& recordable) { recordable.tape.Reset(); });
}

}  // namespace chrono_compute::python

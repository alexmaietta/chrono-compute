// SPDX-License-Identifier: BSD-3-Clause

#include <optional>
#include <utility>
#include <vector>

#include <nanobind/nanobind.h>
#include <nanobind/stl/optional.h>
#include <nanobind/stl/pair.h>
#include <nanobind/stl/vector.h>

#include "bindings.h"
#include "chrono_compute/autodiff/optim/Adam.h"
#include "chrono_compute/autodiff/optim/SGD.h"

namespace chrono_compute::python {

namespace nb = nanobind;
using namespace nb::literals;

namespace {

template <typename Optimizer>
void BindSteps(nb::class_<Optimizer>& optimizer)
{
    optimizer.def_prop_ro("params", [](const Optimizer& self) { return self.GetParameters(); })
        .def_prop_rw("lr", &Optimizer::GetLearningRate, &Optimizer::SetLearningRate)
        .def(
            "step",
            [](Optimizer& self,
               const std::optional<std::vector<AnyArray>>& grads,
               const std::optional<Stream>& stream) {
                const Stream chosen = ChooseStream(stream, self.GetParameters());
                if (grads)
                    self.Step(*grads, chosen);
                else
                    self.Step(chosen);
            },
            "grads"_a = nb::none(),
            "stream"_a = nb::none()
        )
        .def(
            "reset",
            [](Optimizer& self, const std::optional<Stream>& stream) {
                self.Reset(ChooseStream(stream, self.GetParameters()));
            },
            "stream"_a = nb::none()
        );
}

void BindAdam(nb::module_& module)
{
    const optim::AdamOptions defaults;

    nb::class_<optim::Adam> adam(module, "Adam");
    adam.def(
        "__init__",
        [](optim::Adam* self,
           const std::vector<AnyArray>& params,
           double lr,
           const std::pair<double, double>& betas,
           double eps,
           const std::optional<Stream>& stream) {
            new (self) optim::Adam(
                params, ChooseStream(stream, params), {lr, betas.first, betas.second, eps}
            );
        },
        "params"_a,
        "lr"_a = defaults.learning_rate,
        "betas"_a = std::pair(defaults.mean_decay, defaults.square_decay),
        "eps"_a = defaults.epsilon,
        "stream"_a = nb::none()
    );
    BindSteps(adam);
}

void BindSGD(nb::module_& module)
{
    const optim::SGDOptions defaults;

    nb::class_<optim::SGD> sgd(module, "SGD");
    sgd.def(
        "__init__",
        [](optim::SGD* self,
           const std::vector<AnyArray>& params,
           double lr,
           double momentum,
           double dampening,
           double weight_decay,
           bool nesterov,
           const std::optional<Stream>& stream) {
            new (self) optim::SGD(
                params,
                ChooseStream(stream, params),
                {lr, momentum, dampening, weight_decay, nesterov}
            );
        },
        "params"_a,
        "lr"_a = defaults.learning_rate,
        "momentum"_a = defaults.momentum,
        "dampening"_a = defaults.dampening,
        "weight_decay"_a = defaults.weight_decay,
        "nesterov"_a = defaults.nesterov,
        "stream"_a = nb::none()
    );
    BindSteps(sgd);
}

}  // namespace

void BindOptim(nb::module_& module)
{
    nb::module_ optim = module.def_submodule("_optim");
    BindAdam(optim);
    BindSGD(optim);
}

}  // namespace chrono_compute::python

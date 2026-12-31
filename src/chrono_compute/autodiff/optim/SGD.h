// SPDX-License-Identifier: BSD-3-Clause

#pragma once

#include <vector>

#include "chrono_compute/runtime/array/AnyArray.h"
#include "chrono_compute/runtime/device/Stream.h"

namespace chrono_compute::optim {

struct SGDOptions {
    double learning_rate = 1e-3;
    double momentum = 0.0;
    double dampening = 0.0;
    double weight_decay = 0.0;
    bool nesterov = false;
};

class SGD {
  public:
    SGD(std::vector<AnyArray> parameters, const Stream& stream, const SGDOptions& options = {});

    const std::vector<AnyArray>& GetParameters() const;
    double GetLearningRate() const;
    void SetLearningRate(double learning_rate);

    void Step(const Stream& stream);
    void Step(const std::vector<AnyArray>& grads, const Stream& stream);
    void Reset(const Stream& stream);

  private:
    void Descend(const std::vector<AnyArray>& grads, const Stream& stream) const;
    void DescendWithMomentum(const std::vector<AnyArray>& grads, const Stream& stream) const;

    std::vector<AnyArray> m_parameters;
    std::vector<AnyArray> m_velocities;
    AnyArray m_grad_share;
    SGDOptions m_options;
};

}  // namespace chrono_compute::optim

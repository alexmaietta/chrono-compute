// SPDX-License-Identifier: BSD-3-Clause

#pragma once

#include <vector>

#include "chrono_compute/runtime/array/AnyArray.h"
#include "chrono_compute/runtime/device/Stream.h"

namespace chrono_compute::optim {

struct AdamOptions {
    double learning_rate = 1e-3;
    double mean_decay = 0.9;
    double square_decay = 0.999;
    double epsilon = 1e-8;
};

class Adam {
  public:
    Adam(std::vector<AnyArray> parameters, const Stream& stream, const AdamOptions& options = {});

    const std::vector<AnyArray>& GetParameters() const;
    double GetLearningRate() const;
    void SetLearningRate(double learning_rate);

    void Step(const Stream& stream);
    void Step(const std::vector<AnyArray>& grads, const Stream& stream);
    void Reset(const Stream& stream);

  private:
    std::vector<AnyArray> m_parameters;
    std::vector<AnyArray> m_means;
    std::vector<AnyArray> m_squares;
    AnyArray m_weights;
    AdamOptions m_options;
};

}  // namespace chrono_compute::optim

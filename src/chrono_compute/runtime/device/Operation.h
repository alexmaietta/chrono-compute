// SPDX-License-Identifier: BSD-3-Clause

#pragma once

#include <utility>

#include "chrono_compute/runtime/device/Event.h"

namespace chrono_compute {

template <typename T>
class Operation {
  public:
    Operation(T result, Event completion)
        : m_result(std::move(result)),
          m_completion(std::move(completion))
    {
    }

    const T& GetResult() const
    {
        return m_result;
    }

    const Event& GetEvent() const
    {
        return m_completion;
    }

    bool IsComplete() const
    {
        return m_completion.IsComplete();
    }

    void Synchronize() const
    {
        m_completion.Synchronize();
    }

  private:
    T m_result;
    Event m_completion;
};

}  // namespace chrono_compute

// SPDX-License-Identifier: BSD-3-Clause

#pragma once

#include <cstddef>
#include <memory>

namespace chrono_compute {

struct ReadbackState;

class Readback {
  public:
    explicit Readback(std::shared_ptr<const ReadbackState> state);

    size_t GetSize() const;
    bool IsComplete() const;

    void Synchronize() const;
    void Read(size_t offset, void* data, size_t size) const;

  private:
    std::shared_ptr<const ReadbackState> m_state;
};

}  // namespace chrono_compute

// SPDX-License-Identifier: BSD-3-Clause

#pragma once

#include <cstddef>
#include <cstdint>
#include <vector>

#include "chrono_compute/runtime/device/Readback.h"
#include "chrono_compute/runtime/types/DataType.h"

namespace chrono_compute {

class ArrayReadback {
  public:
    ArrayReadback(Readback bytes, const DataType& dtype, std::vector<int32_t> shape);

    const DataType& GetDtype() const;
    const std::vector<int32_t>& GetShape() const;
    size_t GetSize() const;
    bool IsComplete() const;

    void Synchronize() const;
    void Read(void* values) const;

    template <typename T>
    std::vector<T> List() const
    {
        RequireDtype(dtype_for<T>);
        std::vector<T> values(GetSize());
        Read(values.data());
        return values;
    }

  private:
    void RequireDtype(const DataType& dtype) const;

    Readback m_bytes;
    DataType m_dtype;
    std::vector<int32_t> m_shape;
};

}  // namespace chrono_compute

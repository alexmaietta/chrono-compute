// SPDX-License-Identifier: BSD-3-Clause

#pragma once

#include <cstddef>
#include <cstdint>
#include <optional>
#include <vector>

#include "chrono_compute/runtime/array/AnyArray.h"

namespace chrono_compute {

class IndexedArray {
  public:
    IndexedArray(AnyArray data, std::vector<std::optional<AnyArray>> indices, const Stream& stream);

    const AnyArray& GetData() const;
    const std::vector<std::optional<AnyArray>>& GetIndices() const;
    const std::vector<AnyArray>& GetLookups() const;
    const Device& GetDevice() const;
    const DataType& GetDtype() const;
    const std::vector<int32_t>& GetShape() const;
    size_t GetSize() const;

    IndexedArray Detach() const;
    AnyArray Contiguous(const Stream& stream) const;
    void Zero(const Stream& stream) const;
    void Fill(const void* value, const Stream& stream) const;
    void Assign(const AnyArray& values, const Stream& stream) const;

  private:
    AnyArray m_data;
    std::vector<std::optional<AnyArray>> m_indices;
    std::vector<int32_t> m_shape;
    AnyArray m_identity;
    std::vector<AnyArray> m_lookups;
};

}  // namespace chrono_compute

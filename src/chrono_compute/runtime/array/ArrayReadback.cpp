// SPDX-License-Identifier: BSD-3-Clause

#include "chrono_compute/runtime/array/ArrayReadback.h"

#include <utility>

#include "chrono_compute/runtime/core/Error.h"

namespace chrono_compute {

ArrayReadback::ArrayReadback(Readback bytes, const DataType& dtype, std::vector<int32_t> shape)
    : m_bytes(std::move(bytes)),
      m_dtype(dtype),
      m_shape(std::move(shape))
{
}

const DataType& ArrayReadback::GetDtype() const
{
    return m_dtype;
}

const std::vector<int32_t>& ArrayReadback::GetShape() const
{
    return m_shape;
}

size_t ArrayReadback::GetSize() const
{
    return m_bytes.GetSize() / m_dtype.GetSize();
}

bool ArrayReadback::IsComplete() const
{
    return m_bytes.IsComplete();
}

void ArrayReadback::Synchronize() const
{
    m_bytes.Synchronize();
}

void ArrayReadback::Read(void* values) const
{
    m_bytes.Read(0, values, m_bytes.GetSize());
}

void ArrayReadback::RequireDtype(const DataType& dtype) const
{
    if (dtype != m_dtype)
        throw ArgumentError(
            "A readback of {} cannot be listed as {}", m_dtype.GetName(), dtype.GetName()
        );
}

}  // namespace chrono_compute

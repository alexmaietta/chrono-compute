// SPDX-License-Identifier: BSD-3-Clause

#pragma once

#include <cstddef>
#include <cstdint>
#include <memory>
#include <optional>
#include <variant>
#include <vector>

#include "chrono_compute/runtime/array/ArrayReadback.h"
#include "chrono_compute/runtime/device/Buffer.h"
#include "chrono_compute/runtime/device/Stream.h"
#include "chrono_compute/runtime/types/DataType.h"
#include "chrono_compute/runtime/types/ElementLayout.h"

namespace chrono_compute {

struct ArraySlice {
    std::optional<int32_t> start;
    std::optional<int32_t> stop;
    int32_t step = 1;
};

using ArrayIndex = std::variant<int32_t, ArraySlice>;

class AnyArray;
class SpatialStructure;
class Texture;

using HeldResource = std::variant<Texture, AnyArray, SpatialStructure>;

class AnyArray {
  public:
    AnyArray(
        Buffer buffer,
        const DataType& dtype,
        std::vector<int32_t> shape,
        std::vector<int32_t> strides = {},
        size_t offset = 0
    );

    const Device& GetDevice() const;
    const DataType& GetDtype() const;
    const std::vector<int32_t>& GetShape() const;
    const std::vector<int32_t>& GetStrides() const;
    size_t GetSize() const;
    uint64_t GetPtr() const;
    const Buffer& GetBuffer() const;
    size_t GetOffset() const;
    bool IsContiguous() const;

    bool RequiresGrad() const;
    bool RetainsGrad() const;
    std::optional<AnyArray> GetGrad() const;
    AnyArray WithGrad(const Stream& stream) const;
    AnyArray WithGrad(const AnyArray& grad) const;
    AnyArray WithRetainedGrad() const;
    AnyArray Detach() const;

    bool IsAppendable() const;
    std::optional<AnyArray> GetCount() const;
    AnyArray WithCount(const Stream& stream) const;

    std::vector<HeldResource> GetHeldResources() const;
    AnyArray WithHeldResources(std::vector<HeldResource> resources) const;

    AnyArray operator[](const std::vector<ArrayIndex>& indices) const;
    AnyArray Transpose(const std::optional<std::vector<int32_t>>& axes = std::nullopt) const;
    AnyArray Reshape(const std::vector<int32_t>& shape) const;
    AnyArray Flatten() const;
    AnyArray View(const DataType& dtype) const;
    AnyArray Contiguous(const Stream& stream) const;
    AnyArray To(const Stream& stream) const;

    void Zero(const Stream& stream) const;
    void Fill(const void* value, const Stream& stream) const;
    void Write(size_t offset, const void* values, size_t count, const Stream& stream) const;
    void Read(size_t offset, void* values, size_t count, const Stream& stream) const;
    ArrayReadback ReadAsync(const Stream& stream) const;

  private:
    Buffer m_buffer;
    DataType m_dtype;
    std::vector<int32_t> m_shape;
    std::vector<int32_t> m_strides;
    size_t m_offset;
    std::shared_ptr<const AnyArray> m_grad;
    bool m_retains_grad = false;
    std::shared_ptr<const AnyArray> m_count;
    std::shared_ptr<const std::vector<HeldResource>> m_held_resources;
};

AnyArray Empty(const std::vector<int32_t>& shape, const DataType& dtype, const Device& device);
AnyArray Zeros(const std::vector<int32_t>& shape, const DataType& dtype, const Stream& stream);
AnyArray Ones(const std::vector<int32_t>& shape, const DataType& dtype, const Stream& stream);
AnyArray Full(
    const std::vector<int32_t>& shape,
    const DataType& dtype,
    const void* value,
    const Stream& stream
);

AnyArray EmptyLike(const AnyArray& src);
AnyArray ZerosLike(const AnyArray& src, const Stream& stream);
AnyArray OnesLike(const AnyArray& src, const Stream& stream);
AnyArray FullLike(const AnyArray& src, const void* value, const Stream& stream);

void Copy(
    const AnyArray& dest,
    const AnyArray& src,
    const Stream& stream,
    size_t dest_offset = 0,
    size_t src_offset = 0,
    const std::optional<size_t>& count = std::nullopt
);
AnyArray Clone(const AnyArray& src, const Stream& stream);

ElementLayout DescribeElements(const AnyArray& array);
void RequireElementRange(size_t offset, size_t count, size_t size);

}  // namespace chrono_compute

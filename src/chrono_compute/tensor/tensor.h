// SPDX-License-Identifier: BSD-3-Clause
#pragma once

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <initializer_list>
#include <type_traits>

#include <fmt/format.h>
#include <fmt/ranges.h>

#include "chrono_compute/device/kernels/ptr.h"
#include "chrono_compute/device/memory/buffer.h"
#include "chrono_compute/tensor/dtype.h"
#include "chrono_compute/tensor/kernels/view.h"
#include "chrono_compute/tensor_export.h"
#include "chrono_compute/util/span.h"

namespace chrono_compute::tensor {

inline constexpr size_t kMaxAxes = 8;

CHRONO_COMPUTE_TENSOR_API void RequireAxisCount(size_t count);

class Axes {
  public:
    using value_type = int64_t;
    using iterator = int64_t*;
    using const_iterator = const int64_t*;

    Axes() = default;

    Axes(std::initializer_list<int64_t> values)
        : Axes(util::Span<const int64_t>(values.begin(), values.size())) {}

    explicit Axes(util::Span<const int64_t> values) : m_count(values.size()) {
        RequireAxisCount(values.size());
        std::copy(values.begin(), values.end(), m_values.begin());
    }

    size_t size() const {
        return m_count;
    }

    bool empty() const {
        return m_count == 0;
    }

    int64_t* data() {
        return m_values.data();
    }

    const int64_t* data() const {
        return m_values.data();
    }

    int64_t* begin() {
        return data();
    }

    int64_t* end() {
        return data() + m_count;
    }

    const int64_t* begin() const {
        return data();
    }

    const int64_t* end() const {
        return data() + m_count;
    }

    int64_t& operator[](size_t axis) {
        return m_values[axis];
    }

    int64_t operator[](size_t axis) const {
        return m_values[axis];
    }

    int64_t back() const {
        return m_values[m_count - 1];
    }

    void push_back(int64_t value) {
        RequireAxisCount(m_count + 1);
        m_values[m_count++] = value;
    }

    friend bool operator==(const Axes& first, const Axes& second) {
        return std::equal(first.begin(), first.end(), second.begin(), second.end());
    }

    friend bool operator!=(const Axes& first, const Axes& second) {
        return !(first == second);
    }

  private:
    std::array<int64_t, kMaxAxes> m_values{};
    size_t m_count = 0;
};

struct Layout {
    Axes shape;
    Axes strides;
    int64_t origin = 0;
};

class CHRONO_COMPUTE_TENSOR_API Tensor {
  public:
    Tensor(const device::BufferRange& storage, DType type, Axes shape);
    Tensor(const device::BufferRange& storage, DType type, Layout layout);

    DType Type() const;
    const Axes& Shape() const;
    const Axes& Strides() const;
    size_t Rank() const;
    int64_t Elements() const;
    uint64_t Bytes() const;
    uint64_t Address() const;
    bool IsContiguous() const;
    const device::BufferRange& Storage() const;
    device::Device& GetDevice() const;

    Tensor Select(size_t axis, int64_t index) const;
    Tensor Slice(size_t axis, int64_t begin, int64_t end, int64_t step = 1) const;
    Tensor Reshape(Axes shape) const;
    Tensor Permute(util::Span<const size_t> order) const;
    Tensor Broadcast(Axes shape) const;
    Tensor Reinterpret(DType type) const;

    void RequireElement(DType type, uint32_t lanes) const;

    template <class T> void RequireElement() const {
        RequireElement(TensorElement<T>::kType, TensorElement<T>::kLanes);
    }

    // NOLINTNEXTLINE(google-explicit-constructor)
    template <class T> operator device::Ptr<T>() const {
        RequireValues<T>();
        RequireFlat(alignof(T));
        return device::Ptr<T>(Address());
    }

    // NOLINTNEXTLINE(google-explicit-constructor)
    template <class T, int N> operator TensorView<T, N>() const {
        RequireValues<T>();
        TensorView<T, N> view{};
        view.data = device::Ptr<T>(Address());
        FillView(ViewLayout({sizeof(T), alignof(T), LanesAxes<T>()}, N), view);
        return view;
    }

    // NOLINTNEXTLINE(google-explicit-constructor)
    template <int N> operator ScalarView<N>() const {
        const size_t bytes = DTypeBytes(m_type);
        ScalarView<N> view{};
        view.elements.data = device::Ptr<uint8_t>(Address());
        view.type = m_type;
        FillView(ViewLayout({bytes, bytes, 0}, N), view.elements);
        return view;
    }

  private:
    struct ViewElement {
        size_t bytes;
        size_t alignment;
        size_t lanesAxes;
    };

    template <class T> void RequireValues() const {
        static_assert(std::is_trivially_copyable_v<T>, "kernels read trivially copyable values");
        if constexpr (IsTensorElement<T>::value) {
            RequireElement<T>();
        } else {
            RequireRecords(sizeof(T));
        }
    }

    template <class T> static constexpr size_t LanesAxes() {
        if constexpr (IsTensorElement<T>::value) {
            return TensorElement<T>::kLanes == 1 ? 0 : 1;
        } else {
            return 1;
        }
    }

    template <class T, int N> static void FillView(const Layout& layout, TensorView<T, N>& view) {
        static_assert(N >= 1 && size_t(N) <= kMaxAxes, "a view has 1 to kMaxAxes axes");
        for (int axis = 0; axis < N; ++axis) {
            view.shape[axis] = static_cast<uint>(layout.shape[size_t(axis)]);
            view.strides[axis] = layout.strides[size_t(axis)];
        }
    }

    void FitStorage();
    Layout ViewLayout(const ViewElement& element, size_t rank) const;
    void RequireAxis(size_t axis) const;
    void RequireRecords(size_t bytes) const;
    void RequireFlat(size_t alignment) const;

    device::BufferRange m_storage;
    DType m_type;
    Layout m_layout;
};

} // namespace chrono_compute::tensor

template <> struct fmt::formatter<chrono_compute::tensor::Axes> {
    constexpr auto parse(fmt::format_parse_context& context) {
        return context.begin();
    }

    auto format(const chrono_compute::tensor::Axes& axes, fmt::format_context& context) const {
        return fmt::format_to(context.out(), "[{}]", fmt::join(axes, ", "));
    }
};

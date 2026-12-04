// SPDX-License-Identifier: BSD-3-Clause
#pragma once

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <initializer_list>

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

} // namespace chrono_compute::tensor

// SPDX-License-Identifier: BSD-3-Clause
#pragma once

#include <array>
#include <cstddef>
#include <iterator>
#include <type_traits>
#include <utility>

namespace chrono_compute::util {

template <class T> class Span {
    template <class Container>
    using Element = std::remove_pointer_t<decltype(std::data(std::declval<Container&>()))>;

    template <class Container>
    using FromContainer = std::enable_if_t<
        !std::is_same_v<std::remove_cv_t<std::remove_reference_t<Container>>, Span> &&
        (std::is_lvalue_reference_v<Container> || std::is_const_v<T>) &&
        std::is_convertible_v<Element<Container> (*)[], T (*)[]> &&
        std::is_convertible_v<decltype(std::size(std::declval<Container&>())), size_t>>;

    template <class Container>
    using BytesFromContainer =
        std::enable_if_t<std::is_same_v<std::remove_const_t<T>, std::byte> &&
                             !std::is_convertible_v<Element<Container> (*)[], T (*)[]> &&
                             std::is_trivially_copyable_v<Element<Container>> &&
                             (std::is_lvalue_reference_v<Container> || std::is_const_v<T>) &&
                             (std::is_const_v<T> || !std::is_const_v<Element<Container>>),
                         int>;

  public:
    using element_type = T;
    using value_type = std::remove_cv_t<T>;
    using size_type = size_t;
    using difference_type = ptrdiff_t;
    using pointer = T*;
    using const_pointer = const T*;
    using reference = T&;
    using const_reference = const T&;
    using iterator = T*;
    using reverse_iterator = std::reverse_iterator<T*>;

    constexpr Span() noexcept = default;

    constexpr Span(T* data, size_t size) noexcept : m_data(data), m_size(size) {}

    constexpr Span(T* first, T* last) noexcept
        : m_data(first), m_size(static_cast<size_t>(last - first)) {}

    // NOLINTNEXTLINE(google-explicit-constructor)
    template <size_t N> constexpr Span(T (&array)[N]) noexcept : m_data(array), m_size(N) {}

    template <class Container, class = FromContainer<Container>>
    // NOLINTNEXTLINE(google-explicit-constructor,cppcoreguidelines-missing-std-forward)
    constexpr Span(Container&& container) noexcept(noexcept(std::data(container)))
        : m_data(std::data(container)), m_size(std::size(container)) {}

    template <class Container, BytesFromContainer<Container> = 0>
    // NOLINTNEXTLINE(google-explicit-constructor,cppcoreguidelines-missing-std-forward)
    Span(Container&& container) noexcept
        : m_data(reinterpret_cast<T*>(std::data(container))),
          m_size(std::size(container) * sizeof(Element<Container>)) {}

    template <class U, class = std::enable_if_t<std::is_convertible_v<U (*)[], T (*)[]>>>
    // NOLINTNEXTLINE(google-explicit-constructor)
    constexpr Span(Span<U> other) noexcept : m_data(other.data()), m_size(other.size()) {}

    constexpr T* data() const noexcept {
        return m_data;
    }

    constexpr size_t size() const noexcept {
        return m_size;
    }

    constexpr size_t size_bytes() const noexcept {
        return m_size * sizeof(T);
    }

    [[nodiscard]] constexpr bool empty() const noexcept {
        return m_size == 0;
    }

    constexpr T* begin() const noexcept {
        return m_data;
    }

    constexpr T* end() const noexcept {
        return m_data + m_size;
    }

    constexpr reverse_iterator rbegin() const noexcept {
        return reverse_iterator(end());
    }

    constexpr reverse_iterator rend() const noexcept {
        return reverse_iterator(begin());
    }

    constexpr T& operator[](size_t index) const noexcept {
        return m_data[index];
    }

    constexpr T& front() const noexcept {
        return m_data[0];
    }

    constexpr T& back() const noexcept {
        return m_data[m_size - 1];
    }

    constexpr Span first(size_t count) const noexcept {
        return {m_data, count};
    }

    constexpr Span last(size_t count) const noexcept {
        return {m_data + m_size - count, count};
    }

    constexpr Span subspan(size_t offset, size_t count = size_t(-1)) const noexcept {
        return {m_data + offset, count == size_t(-1) ? m_size - offset : count};
    }

  private:
    T* m_data = nullptr;
    size_t m_size = 0;
};

template <class T, size_t N> Span(T (&)[N]) -> Span<T>;
template <class T, size_t N> Span(std::array<T, N>&) -> Span<T>;
template <class T, size_t N> Span(const std::array<T, N>&) -> Span<const T>;
template <class Container>
Span(Container&) -> Span<std::remove_pointer_t<decltype(std::data(std::declval<Container&>()))>>;

} // namespace chrono_compute::util

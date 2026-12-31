// SPDX-License-Identifier: BSD-3-Clause

#pragma once

#include <cstdint>
#include <optional>
#include <utility>

#include <nanobind/nanobind.h>
#include <nanobind/stl/optional.h>

#include "chrono_compute/runtime/array/AnyArray.h"
#include "chrono_compute/runtime/array/Array.h"

namespace nanobind::detail {

template <typename T, int N>
struct type_caster<chrono_compute::Array<T, N>> {
    using Value = chrono_compute::Array<T, N>;
    using AnyArrayCaster = make_caster<chrono_compute::AnyArray>;
    static constexpr auto Name = AnyArrayCaster::Name;
    template <typename Target>
    using Cast = movable_cast_t<Target>;

    template <typename Target>
    bool can_cast() const noexcept
    {
        return Value::Matches(*m_array);
    }

    bool from_python(handle source, uint32_t flags, cleanup_list* cleanup) noexcept
    {
        AnyArrayCaster caster;
        const bool is_array = caster.from_python(source, flags, cleanup) &&
                              caster.template can_cast<chrono_compute::AnyArray>();
        if (is_array)
            m_array.emplace(caster.operator chrono_compute::AnyArray&());
        return is_array;
    }

    static handle from_cpp(const Value& array, rv_policy, cleanup_list* cleanup) noexcept
    {
        const chrono_compute::AnyArray& untyped = array;
        return AnyArrayCaster::from_cpp(untyped, rv_policy::copy, cleanup);
    }

    explicit operator Value*()
    {
        return &m_value.emplace(*m_array);
    }
    explicit operator Value&()
    {
        return m_value.emplace(*m_array);
    }
    explicit operator Value&&()
    {
        return std::move(m_value.emplace(*m_array));
    }

  private:
    std::optional<chrono_compute::AnyArray> m_array;
    std::optional<Value> m_value;
};

template <typename T, int N>
struct type_caster<std::optional<chrono_compute::Array<T, N>>> {
    using Value = std::optional<chrono_compute::Array<T, N>>;
    using ArrayCaster = make_caster<chrono_compute::Array<T, N>>;
    static constexpr auto Name = optional_name(ArrayCaster::Name);
    template <typename Target>
    using Cast = movable_cast_t<Target>;

    template <typename Target>
    bool can_cast() const noexcept
    {
        return m_is_none || m_array.template can_cast<chrono_compute::Array<T, N>>();
    }

    bool from_python(handle source, uint32_t flags, cleanup_list* cleanup) noexcept
    {
        m_is_none = source.is_none();
        return m_is_none || m_array.from_python(source, flags, cleanup);
    }

    static handle from_cpp(const Value& array, rv_policy policy, cleanup_list* cleanup) noexcept
    {
        return array ? ArrayCaster::from_cpp(*array, policy, cleanup) : none().release();
    }

    explicit operator Value*()
    {
        return &Convert();
    }
    explicit operator Value&()
    {
        return Convert();
    }
    explicit operator Value&&()
    {
        return std::move(Convert());
    }

  private:
    Value& Convert()
    {
        if (!m_is_none)
            m_value = m_array.operator chrono_compute::Array<T, N>&();
        return m_value;
    }

    bool m_is_none = false;
    ArrayCaster m_array;
    Value m_value;
};

}  // namespace nanobind::detail

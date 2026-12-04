// SPDX-License-Identifier: BSD-3-Clause
#pragma once

#include <cstddef>
#include <type_traits>

#include <nanobind/nanobind.h>

#include "chrono_compute/device/ref.h"
#include "chrono_compute/util/span.h"

namespace nanobind::detail {

template <class T> struct type_caster<chrono_compute::device::Ref<T>> {
    using Caster = make_caster<T>;
    NB_TYPE_CASTER(chrono_compute::device::Ref<T>, Caster::Name)

    bool from_python(handle source, uint8_t flags, cleanup_list* cleanup) noexcept {
        if (source.is_none()) {
            value = {};
            return true;
        }

        Caster caster;
        if (!caster.from_python(source, flags, cleanup)) {
            return false;
        }
        value = chrono_compute::device::Ref<T>(caster.operator T*());
        return true;
    }

    static handle from_cpp(const chrono_compute::device::Ref<T>& ref, rv_policy,
                           cleanup_list* cleanup) noexcept {
        if (!ref) {
            return none().release();
        }

        static ft_mutex oneWrapperPerObject;
        const ft_lock_guard guard(oneWrapperPerObject);
        T* object = ref.Get();
        const handle result = Caster::from_cpp(object, rv_policy::reference, cleanup);
        if (result.is_valid()) {
            object->Retain();
            keep_alive_cb(result, object,
                          [](void* held) noexcept { static_cast<T*>(held)->Release(); });
        }
        return result;
    }
};

template <class Byte>
struct type_caster<chrono_compute::util::Span<Byte>,
                   std::enable_if_t<std::is_same_v<std::remove_const_t<Byte>, std::byte>, int>> {
    NB_TYPE_CASTER(chrono_compute::util::Span<Byte>,
                   io_name("typing_extensions.Buffer", "memoryview"))

    type_caster() = default;
    type_caster(const type_caster&) = delete;
    type_caster& operator=(const type_caster&) = delete;

    ~type_caster() {
        if (m_viewed) {
            PyBuffer_Release(&m_view);
        }
    }

    bool from_python(handle source, uint8_t, cleanup_list*) noexcept {
        const int access = std::is_const_v<Byte> ? PyBUF_SIMPLE : PyBUF_WRITABLE;
        if (PyObject_GetBuffer(source.ptr(), &m_view, access) != 0) {
            PyErr_Clear();
            return false;
        }

        m_viewed = true;
        value = {static_cast<Byte*>(m_view.buf), static_cast<size_t>(m_view.len)};
        return true;
    }

    static handle from_cpp(chrono_compute::util::Span<Byte> bytes, rv_policy,
                           cleanup_list*) noexcept {
        const int access = std::is_const_v<Byte> ? PyBUF_READ : PyBUF_WRITE;
        return PyMemoryView_FromMemory(
            reinterpret_cast<char*>(const_cast<std::byte*>(bytes.data())),
            static_cast<Py_ssize_t>(bytes.size()), access);
    }

  private:
    Py_buffer m_view{};
    bool m_viewed = false;
};

} // namespace nanobind::detail

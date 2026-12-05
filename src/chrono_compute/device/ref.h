// SPDX-License-Identifier: BSD-3-Clause
#pragma once

#include <atomic>
#include <cstddef>
#include <cstdint>
#include <type_traits>
#include <utility>

#include "chrono_compute/device_export.h"

namespace chrono_compute::device {

class CHRONO_COMPUTE_DEVICE_API RefCounted {
  public:
    RefCounted() = default;
    RefCounted(const RefCounted&) = delete;
    RefCounted& operator=(const RefCounted&) = delete;
    virtual ~RefCounted();

    void Retain() const noexcept {
        m_count.fetch_add(1, std::memory_order_relaxed);
    }

    void Release() const noexcept {
        if (m_count.fetch_sub(1, std::memory_order_acq_rel) == 1) {
            delete this;
        }
    }

  private:
    mutable std::atomic<uint32_t> m_count{0};
};

template <class T> class Ref {
  public:
    Ref() = default;

    // NOLINTNEXTLINE(google-explicit-constructor)
    Ref(std::nullptr_t) {}

    explicit Ref(T* pointer) : m_pointer(pointer) {
        if (m_pointer) {
            m_pointer->Retain();
        }
    }

    Ref(const Ref& other) : Ref(other.m_pointer) {}

    Ref(Ref&& other) noexcept : m_pointer(std::exchange(other.m_pointer, nullptr)) {}

    template <class U, class = std::enable_if_t<std::is_convertible_v<U*, T*>>>
    // NOLINTNEXTLINE(google-explicit-constructor)
    Ref(const Ref<U>& other) : Ref(other.Get()) {}

    ~Ref() {
        Reset();
    }

    Ref& operator=(Ref other) noexcept {
        std::swap(m_pointer, other.m_pointer);
        return *this;
    }

    void Reset() noexcept {
        if (T* pointer = std::exchange(m_pointer, nullptr)) {
            pointer->Release();
        }
    }

    T* Get() const noexcept {
        return m_pointer;
    }

    T* operator->() const noexcept {
        return m_pointer;
    }

    T& operator*() const noexcept {
        return *m_pointer;
    }

    explicit operator bool() const noexcept {
        return m_pointer != nullptr;
    }

    friend bool operator==(const Ref& a, const Ref& b) noexcept {
        return a.m_pointer == b.m_pointer;
    }

    friend bool operator!=(const Ref& a, const Ref& b) noexcept {
        return a.m_pointer != b.m_pointer;
    }

  private:
    T* m_pointer = nullptr;
};

template <class T, class... Args> Ref<T> MakeRef(Args&&... args) {
    return Ref<T>(new T(std::forward<Args>(args)...));
}

} // namespace chrono_compute::device

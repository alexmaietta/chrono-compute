// SPDX-License-Identifier: BSD-3-Clause
#pragma once

#include "chrono_compute/device/kernels/shared.h"

#ifdef __SLANG__

namespace chrono_compute::device {

typealias Ptr<T> = ::Ptr<T>;

bool IsNull<T>(Ptr<T> pointer) {
    return uint64_t(pointer) == 0;
}

Ptr<T> Advance<T>(Ptr<T> pointer, int64_t count) {
    return Ptr<T>(uint64_t(pointer) + uint64_t(count) * sizeof(T));
}

T Load<T>(Ptr<T> pointer, int64_t index) {
    return *Advance(pointer, index);
}

void Store<T>(Ptr<T> pointer, int64_t index, T value) {
    *Advance(pointer, index) = value;
}

Ptr<U> Retype<U, T>(Ptr<T> pointer) {
    return Ptr<U>(pointer);
}

} // namespace chrono_compute::device

#else

#include <cstdint>
#include <type_traits>

namespace chrono_compute::device {

class Buffer;
class BufferRange;

template <class Range>
constexpr bool kAddressedMemory =
    std::is_same_v<Range, Buffer> || std::is_same_v<Range, BufferRange>;

template <class T> struct Ptr {
    uint64_t address = 0;

    constexpr Ptr() = default;

    constexpr explicit Ptr(uint64_t value) : address(value) {}

    template <class Range, class = std::enable_if_t<kAddressedMemory<Range>>>
    // NOLINTNEXTLINE(google-explicit-constructor)
    Ptr(const Range& range) : address(range.Address()) {}
};

template <class T> constexpr bool IsNull(Ptr<T> pointer) {
    return pointer.address == 0;
}

template <class T> T Load(Ptr<T> pointer, int64_t index) {
    return reinterpret_cast<const T*>(static_cast<uintptr_t>(pointer.address))[index];
}

template <class T> void Store(Ptr<T> pointer, int64_t index, T value) {
    reinterpret_cast<T*>(static_cast<uintptr_t>(pointer.address))[index] = value;
}

template <class U, class T> constexpr Ptr<U> Retype(Ptr<T> pointer) {
    return Ptr<U>(pointer.address);
}

static_assert(sizeof(Ptr<float>) == 8, "a device pointer is one 64-bit address");
static_assert(std::is_trivially_copyable_v<Ptr<float>>, "device pointers copy as bytes");

} // namespace chrono_compute::device

#endif

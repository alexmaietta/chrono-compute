// SPDX-License-Identifier: BSD-3-Clause
#pragma once

#include <atomic>
#include <cstdint>
#include <cstring>
#include <functional>
#include <type_traits>

#if defined(_MSC_VER) && !defined(__clang__)
#include <intrin.h>
#endif

namespace chrono_compute::device {

template <class T> constexpr bool kHostAtomicSize = sizeof(T) == 4 || sizeof(T) == 8;

template <class To, class From> To HostBitCast(From value) {
    static_assert(sizeof(To) == sizeof(From), "a bit cast keeps the size");
    To cast;
    std::memcpy(&cast, &value, sizeof(To));
    return cast;
}

template <class T> bool HostSameBits(T first, T second) {
    return std::memcmp(&first, &second, sizeof(T)) == 0;
}

#if defined(_MSC_VER) && !defined(__clang__)

template <class T> T HostAtomicLoad(const T* target) {
    static_assert(kHostAtomicSize<T>, "host atomics take 4- or 8-byte values");
    if constexpr (sizeof(T) == 8) {
        return HostBitCast<T>(
            __iso_volatile_load64(reinterpret_cast<const volatile __int64*>(target)));
    } else {
        return HostBitCast<T>(__iso_volatile_load32(reinterpret_cast<const volatile int*>(target)));
    }
}

template <class T> T HostAtomicCompareExchange(T* target, T compare, T value) {
    static_assert(kHostAtomicSize<T>, "host atomics take 4- or 8-byte values");
    if constexpr (sizeof(T) == 8) {
        return HostBitCast<T>(_InterlockedCompareExchange64(
            reinterpret_cast<volatile __int64*>(target), HostBitCast<__int64>(value),
            HostBitCast<__int64>(compare)));
    } else {
        return HostBitCast<T>(_InterlockedCompareExchange(reinterpret_cast<volatile long*>(target),
                                                          HostBitCast<long>(value),
                                                          HostBitCast<long>(compare)));
    }
}

template <class T> T HostAtomicFetchAdd(T* target, T value) {
    if constexpr (sizeof(T) == 8) {
        return HostBitCast<T>(_InterlockedExchangeAdd64(reinterpret_cast<volatile __int64*>(target),
                                                        HostBitCast<__int64>(value)));
    } else {
        return HostBitCast<T>(_InterlockedExchangeAdd(reinterpret_cast<volatile long*>(target),
                                                      HostBitCast<long>(value)));
    }
}

#else

template <class T> T HostAtomicLoad(const T* target) {
    static_assert(kHostAtomicSize<T>, "host atomics take 4- or 8-byte values");
    T value;
    __atomic_load(target, &value, __ATOMIC_RELAXED);
    return value;
}

template <class T> T HostAtomicCompareExchange(T* target, T compare, T value) {
    static_assert(kHostAtomicSize<T>, "host atomics take 4- or 8-byte values");
    __atomic_compare_exchange(target, &compare, &value, false, __ATOMIC_RELAXED, __ATOMIC_RELAXED);
    return compare;
}

template <class T> T HostAtomicFetchAdd(T* target, T value) {
    return __atomic_fetch_add(target, value, __ATOMIC_RELAXED);
}

#endif

template <class T, class Replaces> T HostAtomicReplaceWhile(T* target, T value, Replaces replaces) {
    T current = HostAtomicLoad(target);
    while (replaces(value, current)) {
        const T seen = HostAtomicCompareExchange(target, current, value);
        if (HostSameBits(seen, current)) {
            break;
        }
        current = seen;
    }
    return current;
}

template <class T> T HostAtomicAdd(T* target, T value) {
    if constexpr (std::is_integral_v<T>) {
        return HostAtomicFetchAdd(target, value);
    } else {
        T current = HostAtomicLoad(target);
        for (;;) {
            const T seen = HostAtomicCompareExchange(target, current, T(current + value));
            if (HostSameBits(seen, current)) {
                return current;
            }
            current = seen;
        }
    }
}

template <class T> T HostAtomicMin(T* target, T value) {
    return HostAtomicReplaceWhile(target, value, std::less<T>());
}

template <class T> T HostAtomicMax(T* target, T value) {
    return HostAtomicReplaceWhile(target, value, std::greater<T>());
}

inline void HostFenceDeviceMemory() {
    std::atomic_thread_fence(std::memory_order_seq_cst);
}

} // namespace chrono_compute::device

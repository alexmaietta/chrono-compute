// SPDX-License-Identifier: BSD-3-Clause

struct alignas(16) float4 {
    float x, y, z, w;
};

inline thread_local CpuBlockScheduler* block_scheduler = nullptr;

inline void WaitAtBarrier()
{
    if (block_scheduler)
        block_scheduler->WaitAtBarrier();
}

template <typename T, typename Combine>
inline T CombineAtomically(T* address, const Combine& combine)
{
    ::std::atomic<T>& target = *reinterpret_cast<::std::atomic<T>*>(address);
    T found = target.load(::std::memory_order_relaxed);
    while (!target.compare_exchange_weak(found, combine(found), ::std::memory_order_relaxed))
    {
    }
    return found;
}

template <typename T, typename V>
inline T atomicAdd(T* address, V value)
{
    if constexpr (::std::is_integral_v<T>)
        return reinterpret_cast<::std::atomic<T>*>(address)->fetch_add(
            T(value), ::std::memory_order_relaxed
        );
    else
        return CombineAtomically(address, [&](T found) { return T(found + T(value)); });
}

template <typename T, typename V>
inline T atomicSub(T* address, V value)
{
    return atomicAdd(address, T(-T(value)));
}

template <typename T, typename V>
inline T atomicMin(T* address, V value)
{
    return CombineAtomically(address, [&](T found) { return T(value) < found ? T(value) : found; });
}

template <typename T, typename V>
inline T atomicMax(T* address, V value)
{
    return CombineAtomically(address, [&](T found) { return T(value) > found ? T(value) : found; });
}

template <typename T, typename V>
inline T atomicExch(T* address, V value)
{
    return reinterpret_cast<::std::atomic<T>*>(address)->exchange(
        T(value), ::std::memory_order_relaxed
    );
}

template <typename T, typename C, typename V>
inline T atomicCAS(T* address, C compare, V value)
{
    T found = T(compare);
    reinterpret_cast<::std::atomic<T>*>(address)->compare_exchange_strong(
        found, T(value), ::std::memory_order_relaxed
    );
    return found;
}

template <typename T, typename V>
inline T atomicAnd(T* address, V value)
{
    return reinterpret_cast<::std::atomic<T>*>(address)->fetch_and(
        T(value), ::std::memory_order_relaxed
    );
}

template <typename T, typename V>
inline T atomicOr(T* address, V value)
{
    return reinterpret_cast<::std::atomic<T>*>(address)->fetch_or(
        T(value), ::std::memory_order_relaxed
    );
}

template <typename T, typename V>
inline T atomicXor(T* address, V value)
{
    return reinterpret_cast<::std::atomic<T>*>(address)->fetch_xor(
        T(value), ::std::memory_order_relaxed
    );
}

inline uint32_t __float_as_uint(float value)
{
    return __builtin_bit_cast(uint32_t, value);
}

inline int32_t __float_as_int(float value)
{
    return __builtin_bit_cast(int32_t, value);
}

inline float __uint_as_float(uint32_t bits)
{
    return __builtin_bit_cast(float, bits);
}

inline float __int_as_float(int32_t bits)
{
    return __builtin_bit_cast(float, bits);
}

inline longlong __double_as_longlong(double value)
{
    return __builtin_bit_cast(longlong, value);
}

inline double __longlong_as_double(longlong bits)
{
    return __builtin_bit_cast(double, bits);
}

#if defined(_MSC_VER) && !defined(__clang__)
inline int __popcll(ulonglong value)
{
    return static_cast<int>(__popcnt64(value));
}

inline int __clzll(ulonglong value)
{
    unsigned long highest = 0;
    return _BitScanReverse64(&highest, value) ? 63 - static_cast<int>(highest) : 64;
}

inline int __ffsll(ulonglong value)
{
    unsigned long lowest = 0;
    return _BitScanForward64(&lowest, value) ? static_cast<int>(lowest) + 1 : 0;
}
#else
inline int __popcll(ulonglong value)
{
    return __builtin_popcountll(value);
}

inline int __clzll(ulonglong value)
{
    return value == 0 ? 64 : __builtin_clzll(value);
}

inline int __ffsll(ulonglong value)
{
    return __builtin_ffsll(static_cast<longlong>(value));
}
#endif

inline int __popc(uint32_t value)
{
    return __popcll(value);
}

inline int __clz(uint32_t value)
{
    return __clzll(value) - 32;
}

inline int __ffs(uint32_t value)
{
    return __ffsll(value);
}

inline uint32_t __brev(uint32_t value)
{
    value = (value >> 1 & 0x55555555u) | (value & 0x55555555u) << 1;
    value = (value >> 2 & 0x33333333u) | (value & 0x33333333u) << 2;
    value = (value >> 4 & 0x0F0F0F0Fu) | (value & 0x0F0F0F0Fu) << 4;
    value = (value >> 8 & 0x00FF00FFu) | (value & 0x00FF00FFu) << 8;
    return value >> 16 | value << 16;
}

inline uint64_t __brevll(uint64_t value)
{
    return uint64_t(__brev(uint32_t(value))) << 32 | __brev(uint32_t(value >> 32));
}

inline float fminf(float a, float b)
{
    const float chosen = a < b ? a : b;
    return b != b ? a : chosen;
}

inline float fmaxf(float a, float b)
{
    const float chosen = a > b ? a : b;
    return b != b ? a : chosen;
}

inline double fmin(double a, double b)
{
    const double chosen = a < b ? a : b;
    return b != b ? a : chosen;
}

inline double fmax(double a, double b)
{
    const double chosen = a > b ? a : b;
    return b != b ? a : chosen;
}

inline float rsqrtf(float value)
{
    return 1.0f / ::sqrtf(value);
}

inline double rsqrt(double value)
{
    return 1.0 / ::sqrt(value);
}

inline void sincosf(float angle, float* sine, float* cosine)
{
    *sine = ::sinf(angle);
    *cosine = ::cosf(angle);
}

inline void sincos(double angle, double* sine, double* cosine)
{
    *sine = ::sin(angle);
    *cosine = ::cos(angle);
}

inline ushort ConvertFloatToHalfBits(float value)
{
    constexpr uint32_t float_infinity = 0x7F800000u;
    constexpr uint32_t half_infinity = 0x7C00u;
    constexpr uint32_t half_quiet_nan = 0x7E00u;
    constexpr uint32_t smallest_overflow = 0x477FF000u;
    constexpr uint32_t smallest_normal = 0x38800000u;
    constexpr uint32_t exponent_rebias = 0x38000000u;
    constexpr float subnormal_magic = 0.5f;

    const uint32_t bits = __float_as_uint(value);
    const uint32_t sign = bits >> 16 & 0x8000u;
    const uint32_t magnitude = bits & 0x7FFFFFFFu;
    if (magnitude > float_infinity)
        return ushort(sign | half_quiet_nan | (magnitude >> 13 & 0x3FFu));
    if (magnitude >= smallest_overflow)
        return ushort(sign | half_infinity);
    if (magnitude < smallest_normal)
    {
        const float aligned = __uint_as_float(magnitude) + subnormal_magic;
        return ushort(sign | (__float_as_uint(aligned) - __float_as_uint(subnormal_magic)));
    }

    const uint32_t rebased = magnitude - exponent_rebias;
    const uint32_t is_odd = rebased >> 13 & 1u;
    return ushort(sign | (rebased + 0xFFFu + is_odd) >> 13);
}

inline float ConvertHalfBitsToFloat(ushort bits)
{
    constexpr uint32_t shifted_infinity = 0x0F800000u;
    constexpr uint32_t infinity_rebias = 0x70000000u;
    constexpr float exponent_scale = 0x1p112f;

    const uint32_t shifted = uint32_t(bits & 0x7FFFu) << 13;
    const uint32_t sign = uint32_t(bits & 0x8000u) << 16;
    const uint32_t magnitude = shifted >= shifted_infinity
                                   ? shifted + infinity_rebias
                                   : __float_as_uint(__uint_as_float(shifted) * exponent_scale);
    return __uint_as_float(sign | magnitude);
}

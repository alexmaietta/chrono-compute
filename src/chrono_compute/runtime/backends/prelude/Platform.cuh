// SPDX-License-Identifier: BSD-3-Clause

#define SLANG_PRELUDE_EXPORT
#define SLANG_CUDA_CALL __device__
#define SLANG_FORCE_INLINE inline
#define SLANG_INFINITY __builtin_bit_cast(float, 0x7F800000)
#define SLANG_BOUND_CHECK(index, count)
#define SLANG_BOUND_CHECK_BYTE_ADDRESS(index, element_size, size)
#define SLANG_BOUND_CHECK_FIXED_ARRAY(index, count)
#define SLANG_OFFSET_OF(type, member) __builtin_offsetof(type, member)

#ifdef __HIP__
typedef __hip_internal::int8_t int8_t;
typedef __hip_internal::int16_t int16_t;
typedef __hip_internal::int32_t int32_t;
typedef __hip_internal::int64_t int64_t;
typedef __hip_internal::uint8_t uint8_t;
typedef __hip_internal::uint16_t uint16_t;
typedef __hip_internal::uint32_t uint32_t;
typedef __hip_internal::uint64_t uint64_t;
#else
typedef signed char int8_t;
typedef short int16_t;
typedef int int32_t;
typedef long long int64_t;
typedef unsigned char uint8_t;
typedef unsigned short uint16_t;
typedef unsigned int uint32_t;
typedef unsigned long long uint64_t;
#endif

typedef unsigned char uchar;
typedef unsigned short ushort;
typedef unsigned int uint;
typedef long long longlong;
typedef unsigned long long ulonglong;

template <typename TResult, typename TInput>
SLANG_FORCE_INLINE SLANG_CUDA_CALL TResult slang_bit_cast(TInput value)
{
    return __builtin_bit_cast(TResult, value);
}

template <typename T, size_t SIZE>
struct FixedArray {
    SLANG_CUDA_CALL const T& operator[](size_t index) const
    {
        return m_data[index];
    }

    SLANG_CUDA_CALL T& operator[](size_t index)
    {
        return m_data[index];
    }

    T m_data[SIZE];
};

template <typename T>
struct RWStructuredBuffer {
    SLANG_CUDA_CALL T& operator[](size_t index) const
    {
        return data[index];
    }

    T* data;
    size_t count;
};

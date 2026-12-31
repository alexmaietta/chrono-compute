// SPDX-License-Identifier: BSD-3-Clause

#ifndef __HIP__
struct __half {
    __half() = default;

    SLANG_FORCE_INLINE SLANG_CUDA_CALL __half(float value)
    {
        bits = ConvertFloatToHalfBits(value);
    }

    SLANG_FORCE_INLINE SLANG_CUDA_CALL operator float() const
    {
        return ConvertHalfBitsToFloat(bits);
    }

    ushort bits;
};

#define HALF_OPERATOR(OP)                                                                          \
    SLANG_FORCE_INLINE SLANG_CUDA_CALL __half operator OP(__half a, __half b)                      \
    {                                                                                              \
        return float(a) OP float(b);                                                               \
    }

HALF_OPERATOR(+)
HALF_OPERATOR(-)
HALF_OPERATOR(*)
HALF_OPERATOR(/)

#undef HALF_OPERATOR

SLANG_FORCE_INLINE SLANG_CUDA_CALL __half operator-(__half a)
{
    return -float(a);
}

SLANG_FORCE_INLINE SLANG_CUDA_CALL float __half2float(__half value)
{
    return value;
}

SLANG_FORCE_INLINE SLANG_CUDA_CALL __half __float2half(float value)
{
    return value;
}
#endif

SLANG_FORCE_INLINE SLANG_CUDA_CALL __half MakeHalfFromBits(ushort bits)
{
    return slang_bit_cast<__half>(bits);
}

SLANG_FORCE_INLINE SLANG_CUDA_CALL ushort ReadHalfBits(__half value)
{
    return slang_bit_cast<ushort>(value);
}

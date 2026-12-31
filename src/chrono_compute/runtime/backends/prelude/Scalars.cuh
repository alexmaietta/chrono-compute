// SPDX-License-Identifier: BSD-3-Clause

#define SCALAR_UNARY(P, T, name, expr)                                                             \
    SLANG_FORCE_INLINE SLANG_CUDA_CALL T P##_##name(T f)                                           \
    {                                                                                              \
        return expr;                                                                               \
    }

#define SCALAR_BINARY(P, T, name, expr)                                                            \
    SLANG_FORCE_INLINE SLANG_CUDA_CALL T P##_##name(T a, T b)                                      \
    {                                                                                              \
        return expr;                                                                               \
    }

SCALAR_UNARY(F32, float, abs, fabsf(f))
SCALAR_UNARY(F32, float, acos, acosf(f))
SCALAR_UNARY(F32, float, acosh, acoshf(f))
SCALAR_UNARY(F32, float, asin, asinf(f))
SCALAR_UNARY(F32, float, asinh, asinhf(f))
SCALAR_UNARY(F32, float, atan, atanf(f))
SCALAR_UNARY(F32, float, atanh, atanhf(f))
SCALAR_UNARY(F32, float, ceil, ceilf(f))
SCALAR_UNARY(F32, float, cos, cosf(f))
SCALAR_UNARY(F32, float, cosh, coshf(f))
SCALAR_UNARY(F32, float, exp, expf(f))
SCALAR_UNARY(F32, float, exp2, exp2f(f))
SCALAR_UNARY(F32, float, floor, floorf(f))
SCALAR_UNARY(F32, float, frac, f - floorf(f))
SCALAR_UNARY(F32, float, log, logf(f))
SCALAR_UNARY(F32, float, log10, log10f(f))
SCALAR_UNARY(F32, float, log2, log2f(f))
SCALAR_UNARY(F32, float, round, roundf(f))
SCALAR_UNARY(F32, float, rsqrt, rsqrtf(f))
SCALAR_UNARY(F32, float, sin, sinf(f))
SCALAR_UNARY(F32, float, sinh, sinhf(f))
SCALAR_UNARY(F32, float, sqrt, sqrtf(f))
SCALAR_UNARY(F32, float, tan, tanf(f))
SCALAR_UNARY(F32, float, tanh, tanhf(f))
SCALAR_UNARY(F32, float, trunc, truncf(f))
SCALAR_BINARY(F32, float, atan2, atan2f(a, b))
SCALAR_BINARY(F32, float, fmod, fmodf(a, b))
SCALAR_BINARY(F32, float, max, fmaxf(a, b))
SCALAR_BINARY(F32, float, min, fminf(a, b))
SCALAR_BINARY(F32, float, pow, powf(a, b))
SCALAR_BINARY(F32, float, remainder, remainderf(a, b))

SCALAR_UNARY(F16, __half, abs, fabsf(f))
SCALAR_UNARY(F16, __half, acos, acosf(f))
SCALAR_UNARY(F16, __half, acosh, acoshf(f))
SCALAR_UNARY(F16, __half, asin, asinf(f))
SCALAR_UNARY(F16, __half, asinh, asinhf(f))
SCALAR_UNARY(F16, __half, atan, atanf(f))
SCALAR_UNARY(F16, __half, atanh, atanhf(f))
SCALAR_UNARY(F16, __half, ceil, ceilf(f))
SCALAR_UNARY(F16, __half, cos, cosf(f))
SCALAR_UNARY(F16, __half, cosh, coshf(f))
SCALAR_UNARY(F16, __half, exp, expf(f))
SCALAR_UNARY(F16, __half, exp2, exp2f(f))
SCALAR_UNARY(F16, __half, floor, floorf(f))
SCALAR_UNARY(F16, __half, frac, float(f) - floorf(f))
SCALAR_UNARY(F16, __half, log, logf(f))
SCALAR_UNARY(F16, __half, log10, log10f(f))
SCALAR_UNARY(F16, __half, log2, log2f(f))
SCALAR_UNARY(F16, __half, round, roundf(f))
SCALAR_UNARY(F16, __half, rsqrt, rsqrtf(f))
SCALAR_UNARY(F16, __half, sin, sinf(f))
SCALAR_UNARY(F16, __half, sinh, sinhf(f))
SCALAR_UNARY(F16, __half, sqrt, sqrtf(f))
SCALAR_UNARY(F16, __half, tan, tanf(f))
SCALAR_UNARY(F16, __half, tanh, tanhf(f))
SCALAR_UNARY(F16, __half, trunc, truncf(f))
SCALAR_BINARY(F16, __half, atan2, atan2f(a, b))
SCALAR_BINARY(F16, __half, fmod, fmodf(a, b))
SCALAR_BINARY(F16, __half, max, fmaxf(a, b))
SCALAR_BINARY(F16, __half, min, fminf(a, b))
SCALAR_BINARY(F16, __half, pow, powf(a, b))
SCALAR_BINARY(F16, __half, remainder, remainderf(a, b))

SCALAR_UNARY(F64, double, abs, fabs(f))
SCALAR_UNARY(F64, double, acos, acos(f))
SCALAR_UNARY(F64, double, asin, asin(f))
SCALAR_UNARY(F64, double, atan, atan(f))
SCALAR_UNARY(F64, double, ceil, ceil(f))
SCALAR_UNARY(F64, double, cos, cos(f))
SCALAR_UNARY(F64, double, cosh, cosh(f))
SCALAR_UNARY(F64, double, exp, exp(f))
SCALAR_UNARY(F64, double, exp2, exp2(f))
SCALAR_UNARY(F64, double, floor, floor(f))
SCALAR_UNARY(F64, double, frac, f - floor(f))
SCALAR_UNARY(F64, double, log, log(f))
SCALAR_UNARY(F64, double, log10, log10(f))
SCALAR_UNARY(F64, double, log2, log2(f))
SCALAR_UNARY(F64, double, round, round(f))
SCALAR_UNARY(F64, double, rsqrt, rsqrt(f))
SCALAR_UNARY(F64, double, sin, sin(f))
SCALAR_UNARY(F64, double, sinh, sinh(f))
SCALAR_UNARY(F64, double, sqrt, sqrt(f))
SCALAR_UNARY(F64, double, tan, tan(f))
SCALAR_UNARY(F64, double, tanh, tanh(f))
SCALAR_UNARY(F64, double, trunc, trunc(f))
SCALAR_BINARY(F64, double, atan2, atan2(a, b))
SCALAR_BINARY(F64, double, fmod, fmod(a, b))
SCALAR_BINARY(F64, double, max, fmax(a, b))
SCALAR_BINARY(F64, double, min, fmin(a, b))
SCALAR_BINARY(F64, double, pow, pow(a, b))
SCALAR_BINARY(F64, double, remainder, remainder(a, b))

SCALAR_UNARY(I32, int32_t, abs, f < 0 ? -f : f)
SCALAR_BINARY(I32, int32_t, max, a > b ? a : b)
SCALAR_BINARY(I32, int32_t, min, a < b ? a : b)

SCALAR_UNARY(U32, uint32_t, abs, f)
SCALAR_BINARY(U32, uint32_t, max, a > b ? a : b)
SCALAR_BINARY(U32, uint32_t, min, a < b ? a : b)

SCALAR_UNARY(I64, int64_t, abs, f < 0 ? -f : f)
SCALAR_BINARY(I64, int64_t, max, a > b ? a : b)
SCALAR_BINARY(I64, int64_t, min, a < b ? a : b)

SCALAR_UNARY(U64, uint64_t, abs, f)
SCALAR_BINARY(U64, uint64_t, max, a > b ? a : b)
SCALAR_BINARY(U64, uint64_t, min, a < b ? a : b)

SCALAR_BINARY(I8, int8_t, max, a > b ? a : b)
SCALAR_BINARY(I8, int8_t, min, a < b ? a : b)

SCALAR_BINARY(U8, uint8_t, max, a > b ? a : b)
SCALAR_BINARY(U8, uint8_t, min, a < b ? a : b)

SCALAR_BINARY(I16, int16_t, max, a > b ? a : b)
SCALAR_BINARY(I16, int16_t, min, a < b ? a : b)

SCALAR_BINARY(U16, uint16_t, max, a > b ? a : b)
SCALAR_BINARY(U16, uint16_t, min, a < b ? a : b)

#undef SCALAR_UNARY
#undef SCALAR_BINARY

SLANG_FORCE_INLINE SLANG_CUDA_CALL float F32_fma(float a, float b, float c)
{
    return fmaf(a, b, c);
}

SLANG_FORCE_INLINE SLANG_CUDA_CALL double F64_fma(double a, double b, double c)
{
    return fma(a, b, c);
}

SLANG_FORCE_INLINE SLANG_CUDA_CALL __half F16_fma(__half a, __half b, __half c)
{
    return fmaf(a, b, c);
}

SLANG_FORCE_INLINE SLANG_CUDA_CALL int F16_sign(__half f)
{
    const float value = f;
    return value > 0.0f ? 1 : (value < 0.0f ? -1 : 0);
}

SLANG_FORCE_INLINE SLANG_CUDA_CALL bool F16_isnan(__half f)
{
    return isnan(float(f));
}

SLANG_FORCE_INLINE SLANG_CUDA_CALL bool F16_isinf(__half f)
{
    return isinf(float(f));
}

SLANG_FORCE_INLINE SLANG_CUDA_CALL bool F16_isfinite(__half f)
{
    return isfinite(float(f));
}

SLANG_FORCE_INLINE SLANG_CUDA_CALL int F32_sign(float f)
{
    return f > 0.0f ? 1 : (f < 0.0f ? -1 : 0);
}

SLANG_FORCE_INLINE SLANG_CUDA_CALL int F64_sign(double f)
{
    return f > 0.0 ? 1 : (f < 0.0 ? -1 : 0);
}

SLANG_FORCE_INLINE SLANG_CUDA_CALL bool F32_isnan(float f)
{
    return isnan(f);
}

SLANG_FORCE_INLINE SLANG_CUDA_CALL bool F32_isinf(float f)
{
    return isinf(f);
}

SLANG_FORCE_INLINE SLANG_CUDA_CALL bool F32_isfinite(float f)
{
    return isfinite(f);
}

SLANG_FORCE_INLINE SLANG_CUDA_CALL bool F64_isnan(double f)
{
    return isnan(f);
}

SLANG_FORCE_INLINE SLANG_CUDA_CALL bool F64_isinf(double f)
{
    return isinf(f);
}

SLANG_FORCE_INLINE SLANG_CUDA_CALL bool F64_isfinite(double f)
{
    return isfinite(f);
}

SLANG_FORCE_INLINE SLANG_CUDA_CALL void F32_sincos(float f, float* s, float* c)
{
    sincosf(f, s, c);
}

SLANG_FORCE_INLINE SLANG_CUDA_CALL void F64_sincos(double f, double* s, double* c)
{
    sincos(f, s, c);
}

SLANG_FORCE_INLINE SLANG_CUDA_CALL float F32_frexp(float x, int* e)
{
    return frexpf(x, e);
}

SLANG_FORCE_INLINE SLANG_CUDA_CALL double F64_frexp(double x, int* e)
{
    return frexp(x, e);
}

SLANG_FORCE_INLINE SLANG_CUDA_CALL float F32_modf(float x, float* ip)
{
    return modff(x, ip);
}

SLANG_FORCE_INLINE SLANG_CUDA_CALL double F64_modf(double x, double* ip)
{
    return modf(x, ip);
}

SLANG_FORCE_INLINE SLANG_CUDA_CALL uint32_t F32_asuint(float f)
{
    return __float_as_uint(f);
}

SLANG_FORCE_INLINE SLANG_CUDA_CALL int32_t F32_asint(float f)
{
    return __float_as_int(f);
}

SLANG_FORCE_INLINE SLANG_CUDA_CALL void F64_asuint(double d, uint32_t* low, uint32_t* high)
{
    const uint64_t bits = __double_as_longlong(d);
    *low = uint32_t(bits);
    *high = uint32_t(bits >> 32);
}

SLANG_FORCE_INLINE SLANG_CUDA_CALL void F64_asint(double d, int32_t* low, int32_t* high)
{
    const uint64_t bits = __double_as_longlong(d);
    *low = int32_t(bits);
    *high = int32_t(bits >> 32);
}

SLANG_FORCE_INLINE SLANG_CUDA_CALL float I32_asfloat(int32_t x)
{
    return __int_as_float(x);
}

SLANG_FORCE_INLINE SLANG_CUDA_CALL uint32_t I32_asuint(int32_t x)
{
    return uint32_t(x);
}

SLANG_FORCE_INLINE SLANG_CUDA_CALL float U32_asfloat(uint32_t x)
{
    return __uint_as_float(x);
}

SLANG_FORCE_INLINE SLANG_CUDA_CALL int32_t U32_asint(uint32_t x)
{
    return int32_t(x);
}

SLANG_FORCE_INLINE SLANG_CUDA_CALL double I32_asdouble(int32_t low, int32_t high)
{
    return __longlong_as_double((int64_t(high) << 32) | uint32_t(low));
}

SLANG_FORCE_INLINE SLANG_CUDA_CALL double U32_asdouble(uint32_t low, uint32_t high)
{
    return __longlong_as_double(int64_t((uint64_t(high) << 32) | low));
}

SLANG_FORCE_INLINE SLANG_CUDA_CALL uint32_t U32_countbits(uint32_t v)
{
    return __popc(v);
}

SLANG_FORCE_INLINE SLANG_CUDA_CALL uint32_t I32_countbits(int32_t v)
{
    return __popc(uint32_t(v));
}

SLANG_FORCE_INLINE SLANG_CUDA_CALL uint32_t U64_countbits(uint64_t v)
{
    return __popcll(v);
}

SLANG_FORCE_INLINE SLANG_CUDA_CALL uint32_t I64_countbits(int64_t v)
{
    return __popcll(uint64_t(v));
}

SLANG_FORCE_INLINE SLANG_CUDA_CALL uint32_t U8_countbits(uint8_t v)
{
    return __popc(uint32_t(v));
}

SLANG_FORCE_INLINE SLANG_CUDA_CALL uint32_t I8_countbits(int8_t v)
{
    return __popc(uint32_t(uint8_t(v)));
}

SLANG_FORCE_INLINE SLANG_CUDA_CALL uint32_t U16_countbits(uint16_t v)
{
    return __popc(uint32_t(v));
}

SLANG_FORCE_INLINE SLANG_CUDA_CALL uint32_t I16_countbits(int16_t v)
{
    return __popc(uint32_t(uint16_t(v)));
}

SLANG_FORCE_INLINE SLANG_CUDA_CALL uint32_t U32_firstbitlow(uint32_t v)
{
    return v == 0 ? ~0u : uint32_t(__ffs(v) - 1);
}

SLANG_FORCE_INLINE SLANG_CUDA_CALL uint32_t I32_firstbitlow(int32_t v)
{
    return U32_firstbitlow(uint32_t(v));
}

SLANG_FORCE_INLINE SLANG_CUDA_CALL uint32_t U32_firstbithigh(uint32_t v)
{
    return v == 0 ? ~0u : uint32_t(31 - __clz(v));
}

SLANG_FORCE_INLINE SLANG_CUDA_CALL uint32_t I32_firstbithigh(int32_t v)
{
    return U32_firstbithigh(v < 0 ? ~uint32_t(v) : uint32_t(v));
}

SLANG_FORCE_INLINE SLANG_CUDA_CALL uint32_t U64_firstbitlow(uint64_t v)
{
    return v == 0 ? ~0u : uint32_t(__ffsll(ulonglong(v)) - 1);
}

SLANG_FORCE_INLINE SLANG_CUDA_CALL uint32_t I64_firstbitlow(int64_t v)
{
    return U64_firstbitlow(uint64_t(v));
}

SLANG_FORCE_INLINE SLANG_CUDA_CALL uint32_t U64_firstbithigh(uint64_t v)
{
    return v == 0 ? ~0u : uint32_t(63 - __clzll(longlong(v)));
}

SLANG_FORCE_INLINE SLANG_CUDA_CALL uint32_t I64_firstbithigh(int64_t v)
{
    return U64_firstbithigh(v < 0 ? ~uint64_t(v) : uint64_t(v));
}

SLANG_FORCE_INLINE SLANG_CUDA_CALL uint32_t U32_reversebits(uint32_t v)
{
    return __brev(v);
}

SLANG_FORCE_INLINE SLANG_CUDA_CALL int32_t I32_reversebits(int32_t v)
{
    return int32_t(__brev(uint32_t(v)));
}

SLANG_FORCE_INLINE SLANG_CUDA_CALL uint64_t U64_reversebits(uint64_t v)
{
    return __brevll(v);
}

SLANG_FORCE_INLINE SLANG_CUDA_CALL int64_t I64_reversebits(int64_t v)
{
    return int64_t(__brevll(uint64_t(v)));
}

template <typename T>
SLANG_FORCE_INLINE SLANG_CUDA_CALL int FindSign(T value)
{
    return value > T(0) ? 1 : (value < T(0) ? -1 : 0);
}

#define I8_sign FindSign
#define I16_sign FindSign
#define I32_sign FindSign
#define I64_sign FindSign

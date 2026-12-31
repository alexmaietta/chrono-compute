// SPDX-License-Identifier: BSD-3-Clause

template <typename T, int N>
struct Vector;

template <typename T>
struct Vector<T, 1> {
    T x;
};

template <typename T>
struct Vector<T, 2> {
    T x, y;
};

template <typename T>
struct Vector<T, 3> {
    T x, y, z;
};

template <typename T>
struct Vector<T, 4> {
    T x, y, z, w;
};

template <typename T>
SLANG_FORCE_INLINE SLANG_CUDA_CALL T _slang_vector_get_element(const Vector<T, 1>& v, int)
{
    return v.x;
}

template <typename T>
SLANG_FORCE_INLINE SLANG_CUDA_CALL T _slang_vector_get_element(const Vector<T, 2>& v, int index)
{
    return index == 0 ? v.x : v.y;
}

template <typename T>
SLANG_FORCE_INLINE SLANG_CUDA_CALL T _slang_vector_get_element(const Vector<T, 3>& v, int index)
{
    return index == 0 ? v.x : index == 1 ? v.y : v.z;
}

SLANG_FORCE_INLINE SLANG_CUDA_CALL float _slang_vector_get_element(
    const Vector<float, 3>& v,
    int index
)
{
    constexpr int bits_per_component = 32;
    const uint64_t first_two =
        uint64_t(__float_as_uint(v.y)) << bits_per_component | __float_as_uint(v.x);
    const uint32_t selected = uint32_t(first_two >> (index * bits_per_component));
    return __uint_as_float(index == 2 ? __float_as_uint(v.z) : selected);
}

template <typename T>
SLANG_FORCE_INLINE SLANG_CUDA_CALL T _slang_vector_get_element(const Vector<T, 4>& v, int index)
{
    const T first = index == 0 ? v.x : v.y;
    const T second = index == 2 ? v.z : v.w;
    return index < 2 ? first : second;
}

template <typename T, int N>
SLANG_FORCE_INLINE SLANG_CUDA_CALL T* _slang_vector_get_element_ptr(
    const Vector<T, N>* v,
    int index
)
{
    return const_cast<T*>(&v->x) + index;
}

SLANG_FORCE_INLINE SLANG_CUDA_CALL Vector<float, 4> LoadAlignedVector(
    const Vector<float, 4>* source
)
{
    const float4 value = *reinterpret_cast<const float4*>(source);
    return {value.x, value.y, value.z, value.w};
}

#define VECTOR_BINARY(R, OP)                                                                       \
    template <typename T>                                                                          \
    SLANG_FORCE_INLINE SLANG_CUDA_CALL Vector<R, 1> operator OP(                                   \
        const Vector<T, 1>& a, const Vector<T, 1>& b                                               \
    )                                                                                              \
    {                                                                                              \
        return {R(a.x OP b.x)};                                                                    \
    }                                                                                              \
    template <typename T>                                                                          \
    SLANG_FORCE_INLINE SLANG_CUDA_CALL Vector<R, 2> operator OP(                                   \
        const Vector<T, 2>& a, const Vector<T, 2>& b                                               \
    )                                                                                              \
    {                                                                                              \
        return {R(a.x OP b.x), R(a.y OP b.y)};                                                     \
    }                                                                                              \
    template <typename T>                                                                          \
    SLANG_FORCE_INLINE SLANG_CUDA_CALL Vector<R, 3> operator OP(                                   \
        const Vector<T, 3>& a, const Vector<T, 3>& b                                               \
    )                                                                                              \
    {                                                                                              \
        return {R(a.x OP b.x), R(a.y OP b.y), R(a.z OP b.z)};                                      \
    }                                                                                              \
    template <typename T>                                                                          \
    SLANG_FORCE_INLINE SLANG_CUDA_CALL Vector<R, 4> operator OP(                                   \
        const Vector<T, 4>& a, const Vector<T, 4>& b                                               \
    )                                                                                              \
    {                                                                                              \
        return {R(a.x OP b.x), R(a.y OP b.y), R(a.z OP b.z), R(a.w OP b.w)};                       \
    }

#define VECTOR_SHIFT(OP)                                                                           \
    template <typename T, typename S, int N>                                                       \
    SLANG_FORCE_INLINE SLANG_CUDA_CALL Vector<T, N> operator OP(                                   \
        Vector<T, N> a, const Vector<S, N>& b                                                      \
    )                                                                                              \
    {                                                                                              \
        for (int i = 0; i < N; ++i)                                                                \
            (&a.x)[i] = T((&a.x)[i] OP(&b.x)[i]);                                                  \
        return a;                                                                                  \
    }

#define VECTOR_UNARY(R, OP)                                                                        \
    template <typename T>                                                                          \
    SLANG_FORCE_INLINE SLANG_CUDA_CALL Vector<R, 1> operator OP(const Vector<T, 1>& a)             \
    {                                                                                              \
        return {R(OP a.x)};                                                                        \
    }                                                                                              \
    template <typename T>                                                                          \
    SLANG_FORCE_INLINE SLANG_CUDA_CALL Vector<R, 2> operator OP(const Vector<T, 2>& a)             \
    {                                                                                              \
        return {R(OP a.x), R(OP a.y)};                                                             \
    }                                                                                              \
    template <typename T>                                                                          \
    SLANG_FORCE_INLINE SLANG_CUDA_CALL Vector<R, 3> operator OP(const Vector<T, 3>& a)             \
    {                                                                                              \
        return {R(OP a.x), R(OP a.y), R(OP a.z)};                                                  \
    }                                                                                              \
    template <typename T>                                                                          \
    SLANG_FORCE_INLINE SLANG_CUDA_CALL Vector<R, 4> operator OP(const Vector<T, 4>& a)             \
    {                                                                                              \
        return {R(OP a.x), R(OP a.y), R(OP a.z), R(OP a.w)};                                       \
    }

VECTOR_BINARY(T, +)
VECTOR_BINARY(T, -)
VECTOR_BINARY(T, *)
VECTOR_BINARY(T, /)
VECTOR_BINARY(T, &)
VECTOR_BINARY(T, |)
VECTOR_BINARY(T, ^)
VECTOR_BINARY(bool, ==)
VECTOR_BINARY(bool, !=)
VECTOR_BINARY(bool, <)
VECTOR_BINARY(bool, >)
VECTOR_BINARY(bool, <=)
VECTOR_BINARY(bool, >=)
VECTOR_BINARY(bool, &&)
VECTOR_BINARY(bool, ||)
VECTOR_SHIFT(<<)
VECTOR_SHIFT(>>)
VECTOR_UNARY(T, -)
VECTOR_UNARY(T, ~)
VECTOR_UNARY(bool, !)

#undef VECTOR_UNARY
#undef VECTOR_SHIFT
#undef VECTOR_BINARY

template <typename T>
SLANG_FORCE_INLINE SLANG_CUDA_CALL T _slang_fmod(T a, T b)
{
    return a % b;
}

SLANG_FORCE_INLINE SLANG_CUDA_CALL float _slang_fmod(float a, float b)
{
    return fmodf(a, b);
}

SLANG_FORCE_INLINE SLANG_CUDA_CALL double _slang_fmod(double a, double b)
{
    return fmod(a, b);
}

template <typename T, int N>
SLANG_FORCE_INLINE SLANG_CUDA_CALL Vector<T, N> operator%(Vector<T, N> a, const Vector<T, N>& b)
{
    for (int i = 0; i < N; ++i)
        (&a.x)[i] = _slang_fmod((&a.x)[i], (&b.x)[i]);
    return a;
}

template <typename T>
SLANG_FORCE_INLINE SLANG_CUDA_CALL T _slang_select(bool condition, T a, T b)
{
    return condition ? a : b;
}

template <typename T, int N>
SLANG_FORCE_INLINE SLANG_CUDA_CALL Vector<T, N> _slang_select(
    const Vector<bool, N>& condition,
    Vector<T, N> a,
    const Vector<T, N>& b
)
{
    for (int i = 0; i < N; ++i)
        (&a.x)[i] = (&condition.x)[i] ? (&a.x)[i] : (&b.x)[i];
    return a;
}

template <typename T, int N>
struct GetVectorTypeImpl {
    typedef Vector<T, N> type;

    static SLANG_FORCE_INLINE SLANG_CUDA_CALL type fromScalar(T value)
    {
        type result;
        for (int i = 0; i < N; ++i)
            (&result.x)[i] = value;
        return result;
    }
};

#define PACKED_VECTOR(T)                                                                           \
    typedef Vector<T, 1> Packed_##T##1;                                                            \
    typedef Vector<T, 2> Packed_##T##2;                                                            \
    typedef Vector<T, 3> Packed_##T##3;                                                            \
    typedef Vector<T, 4> Packed_##T##4;                                                            \
    SLANG_FORCE_INLINE SLANG_CUDA_CALL Vector<T, 1> make_packed_##T##1(T x)                        \
    {                                                                                              \
        return {x};                                                                                \
    }                                                                                              \
    SLANG_FORCE_INLINE SLANG_CUDA_CALL Vector<T, 2> make_packed_##T##2(T x)                        \
    {                                                                                              \
        return {x, x};                                                                             \
    }                                                                                              \
    SLANG_FORCE_INLINE SLANG_CUDA_CALL Vector<T, 2> make_packed_##T##2(T x, T y)                   \
    {                                                                                              \
        return {x, y};                                                                             \
    }                                                                                              \
    SLANG_FORCE_INLINE SLANG_CUDA_CALL Vector<T, 3> make_packed_##T##3(T x)                        \
    {                                                                                              \
        return {x, x, x};                                                                          \
    }                                                                                              \
    SLANG_FORCE_INLINE SLANG_CUDA_CALL Vector<T, 3> make_packed_##T##3(T x, T y, T z)              \
    {                                                                                              \
        return {x, y, z};                                                                          \
    }                                                                                              \
    SLANG_FORCE_INLINE SLANG_CUDA_CALL Vector<T, 4> make_packed_##T##4(T x)                        \
    {                                                                                              \
        return {x, x, x, x};                                                                       \
    }                                                                                              \
    SLANG_FORCE_INLINE SLANG_CUDA_CALL Vector<T, 4> make_packed_##T##4(T x, T y, T z, T w)         \
    {                                                                                              \
        return {x, y, z, w};                                                                       \
    }

PACKED_VECTOR(bool)
PACKED_VECTOR(char)
PACKED_VECTOR(uchar)
PACKED_VECTOR(short)
PACKED_VECTOR(ushort)
PACKED_VECTOR(int)
PACKED_VECTOR(uint)
PACKED_VECTOR(longlong)
PACKED_VECTOR(ulonglong)
PACKED_VECTOR(float)
PACKED_VECTOR(double)
PACKED_VECTOR(__half)

#undef PACKED_VECTOR

// SPDX-License-Identifier: BSD-3-Clause

template <typename T, int ROWS, int COLUMNS>
struct Matrix {
    SLANG_FORCE_INLINE SLANG_CUDA_CALL Vector<T, COLUMNS>& operator[](size_t row)
    {
        return rows[row];
    }

    SLANG_FORCE_INLINE SLANG_CUDA_CALL const Vector<T, COLUMNS>& operator[](size_t row) const
    {
        return rows[row];
    }

    Vector<T, COLUMNS> rows[ROWS];
};

template <typename T, int ROWS, int COLUMNS>
SLANG_FORCE_INLINE SLANG_CUDA_CALL Matrix<T, ROWS, COLUMNS> makeMatrix(T value)
{
    Matrix<T, ROWS, COLUMNS> result;
    for (int i = 0; i < ROWS; i++)
        result.rows[i] = GetVectorTypeImpl<T, COLUMNS>::fromScalar(value);
    return result;
}

template <typename T, int ROWS, int COLUMNS, typename... Rows>
SLANG_FORCE_INLINE SLANG_CUDA_CALL Matrix<T, ROWS, COLUMNS> makeMatrix(
    const Vector<T, COLUMNS>& first,
    const Rows&... rest
)
{
    static_assert(sizeof...(Rows) + 1 == ROWS, "a matrix needs one vector per row");
    return Matrix<T, ROWS, COLUMNS>{{first, rest...}};
}

template <typename T, int ROWS, int COLUMNS, typename... Elements>
SLANG_FORCE_INLINE SLANG_CUDA_CALL Matrix<T, ROWS, COLUMNS> makeMatrix(
    T first,
    T second,
    Elements... rest
)
{
    static_assert(sizeof...(Elements) + 2 == ROWS * COLUMNS, "a matrix needs every element");
    const T elements[] = {first, second, T(rest)...};

    Matrix<T, ROWS, COLUMNS> result;
    for (int i = 0; i < ROWS; i++)
    {
        for (int j = 0; j < COLUMNS; j++)
            *_slang_vector_get_element_ptr(&result.rows[i], j) = elements[i * COLUMNS + j];
    }
    return result;
}

template <typename T, int ROWS, int COLUMNS, typename U, int SOURCE_ROWS, int SOURCE_COLUMNS>
SLANG_FORCE_INLINE SLANG_CUDA_CALL Matrix<T, ROWS, COLUMNS> makeMatrix(
    const Matrix<U, SOURCE_ROWS, SOURCE_COLUMNS>& source
)
{
    static_assert(
        ROWS <= SOURCE_ROWS && COLUMNS <= SOURCE_COLUMNS,
        "a matrix can't take elements its source doesn't have"
    );

    Matrix<T, ROWS, COLUMNS> result;
    for (int i = 0; i < ROWS; i++)
    {
        for (int j = 0; j < COLUMNS; j++)
            *_slang_vector_get_element_ptr(&result.rows[i], j) =
                T(_slang_vector_get_element(source.rows[i], j));
    }
    return result;
}

#define MATRIX_BINARY(R, OP)                                                                       \
    template <typename T, int ROWS, int COLUMNS>                                                   \
    SLANG_FORCE_INLINE SLANG_CUDA_CALL Matrix<R, ROWS, COLUMNS> operator OP(                       \
        const Matrix<T, ROWS, COLUMNS>& a, const Matrix<T, ROWS, COLUMNS>& b                       \
    )                                                                                              \
    {                                                                                              \
        Matrix<R, ROWS, COLUMNS> result;                                                           \
        for (int i = 0; i < ROWS; i++)                                                             \
            result.rows[i] = a.rows[i] OP b.rows[i];                                               \
        return result;                                                                             \
    }

#define MATRIX_UNARY(OP)                                                                           \
    template <typename T, int ROWS, int COLUMNS>                                                   \
    SLANG_FORCE_INLINE SLANG_CUDA_CALL Matrix<T, ROWS, COLUMNS> operator OP(                       \
        const Matrix<T, ROWS, COLUMNS>& a                                                          \
    )                                                                                              \
    {                                                                                              \
        Matrix<T, ROWS, COLUMNS> result;                                                           \
        for (int i = 0; i < ROWS; i++)                                                             \
            result.rows[i] = OP a.rows[i];                                                         \
        return result;                                                                             \
    }

#define MATRIX_SHIFT(OP)                                                                           \
    template <typename T, typename S, int ROWS, int COLUMNS>                                       \
    SLANG_FORCE_INLINE SLANG_CUDA_CALL Matrix<T, ROWS, COLUMNS> operator OP(                       \
        const Matrix<T, ROWS, COLUMNS>& a, const Matrix<S, ROWS, COLUMNS>& b                       \
    )                                                                                              \
    {                                                                                              \
        Matrix<T, ROWS, COLUMNS> result;                                                           \
        for (int i = 0; i < ROWS; i++)                                                             \
            result.rows[i] = a.rows[i] OP b.rows[i];                                               \
        return result;                                                                             \
    }                                                                                              \
    template <typename T, typename S, int ROWS, int COLUMNS>                                       \
    SLANG_FORCE_INLINE SLANG_CUDA_CALL Matrix<T, ROWS, COLUMNS> operator OP(                       \
        const Matrix<T, ROWS, COLUMNS>& a, S b                                                     \
    )                                                                                              \
    {                                                                                              \
        return a OP makeMatrix<S, ROWS, COLUMNS>(b);                                               \
    }

MATRIX_BINARY(T, +)
MATRIX_BINARY(T, -)
MATRIX_BINARY(T, *)
MATRIX_BINARY(T, /)
MATRIX_BINARY(T, %)
MATRIX_BINARY(T, &)
MATRIX_BINARY(T, |)
MATRIX_BINARY(T, ^)
MATRIX_BINARY(bool, ==)
MATRIX_BINARY(bool, !=)
MATRIX_BINARY(bool, <)
MATRIX_BINARY(bool, >)
MATRIX_BINARY(bool, <=)
MATRIX_BINARY(bool, >=)
MATRIX_UNARY(-)
MATRIX_UNARY(~)
MATRIX_UNARY(!)
MATRIX_SHIFT(<<)
MATRIX_SHIFT(>>)

#undef MATRIX_SHIFT
#undef MATRIX_UNARY
#undef MATRIX_BINARY

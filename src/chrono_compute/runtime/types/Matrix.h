// SPDX-License-Identifier: BSD-3-Clause

#pragma once

#include "chrono_compute/runtime/types/Vector.h"

namespace chrono_compute {

#ifdef __SLANG__
struct Matrix<T, let R : int, let C : int> {
    Vector<T, C> rows[R];

    __subscript(int row)->Vector<T, C>
    {
        get
        {
            return rows[row];
        }
        set
        {
            rows[row] = newValue;
        }
    }

    __subscript(int row, int column)->T
    {
        get
        {
            return rows[row].components[column];
        }
        set
        {
            rows[row].components[column] = newValue;
        }
    }
};

typealias Mat22 = matrix<float, 2, 2>;
typealias Mat33 = matrix<float, 3, 3>;
typealias Mat44 = matrix<float, 4, 4>;

typealias Mat22h = matrix<half, 2, 2>;
typealias Mat33h = matrix<half, 3, 3>;
typealias Mat44h = matrix<half, 4, 4>;

typealias Mat22f = matrix<float, 2, 2>;
typealias Mat33f = matrix<float, 3, 3>;
typealias Mat44f = matrix<float, 4, 4>;

typealias Mat22d = matrix<double, 2, 2>;
typealias Mat33d = matrix<double, 3, 3>;
typealias Mat44d = matrix<double, 4, 4>;

typealias SpatialMatrix = Matrix<float, 6, 6>;
typealias SpatialMatrixh = Matrix<half, 6, 6>;
typealias SpatialMatrixf = Matrix<float, 6, 6>;
typealias SpatialMatrixd = Matrix<double, 6, 6>;
#else
template <typename T, int R, int C>
struct Matrix {
    template <typename U>
    constexpr explicit operator Matrix<U, R, C>() const
    {
        Matrix<U, R, C> converted = {};
        for (int row = 0; row < R; ++row)
            converted.rows[row] = Vector<U, C>(rows[row]);
        return converted;
    }

    Vector<T, C> rows[R];
};

template <typename T, int R, int C>
constexpr bool operator==(const Matrix<T, R, C>& first, const Matrix<T, R, C>& second)
{
    for (int row = 0; row < R; ++row)
        if (!(first.rows[row] == second.rows[row]))
            return false;
    return true;
}

using Mat22 = Matrix<float, 2, 2>;
using Mat33 = Matrix<float, 3, 3>;
using Mat44 = Matrix<float, 4, 4>;

using Mat22h = Matrix<Half, 2, 2>;
using Mat33h = Matrix<Half, 3, 3>;
using Mat44h = Matrix<Half, 4, 4>;

using Mat22f = Matrix<float, 2, 2>;
using Mat33f = Matrix<float, 3, 3>;
using Mat44f = Matrix<float, 4, 4>;

using Mat22d = Matrix<double, 2, 2>;
using Mat33d = Matrix<double, 3, 3>;
using Mat44d = Matrix<double, 4, 4>;

using SpatialMatrix = Matrix<float, 6, 6>;
using SpatialMatrixh = Matrix<Half, 6, 6>;
using SpatialMatrixf = Matrix<float, 6, 6>;
using SpatialMatrixd = Matrix<double, 6, 6>;
#endif

}  // namespace chrono_compute

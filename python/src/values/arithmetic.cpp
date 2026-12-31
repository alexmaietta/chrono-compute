// SPDX-License-Identifier: BSD-3-Clause

#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <limits>
#include <optional>
#include <string>
#include <type_traits>
#include <vector>

#include <nanobind/nanobind.h>

#include "bindings.h"
#include "chrono_compute/runtime/core/Error.h"
#include "chrono_compute/runtime/types/DataType.h"
#include "values/values.h"

namespace nb = nanobind;

namespace chrono_compute::python {

namespace {

template <typename Scalar>
using Number = std::conditional_t<
    std::is_same_v<Scalar, Half> || std::is_same_v<Scalar, BFloat16>,
    float,
    std::conditional_t<std::is_same_v<Scalar, Bool>, int32_t, Scalar>>;

template <typename Scalar>
using Numbers = std::vector<Number<Scalar>>;

template <typename Scalar>
Numbers<Scalar> ReadNumbers(nb::handle value)
{
    const std::vector<std::byte>& bytes = nb::cast<const Value&>(value).bytes;
    Numbers<Scalar> numbers(bytes.size() / sizeof(Scalar));
    for (size_t index = 0; index < numbers.size(); ++index)
    {
        Scalar scalar;
        std::memcpy(&scalar, bytes.data() + index * sizeof(Scalar), sizeof(Scalar));
        numbers[index] = static_cast<Number<Scalar>>(scalar);
    }
    return numbers;
}

template <typename Scalar>
nb::object MakeValue(nb::handle value_class, const Numbers<Scalar>& numbers)
{
    nb::object value = value_class();
    std::vector<std::byte>& bytes = nb::cast<Value&>(value).bytes;
    for (size_t index = 0; index < numbers.size(); ++index)
    {
        const Scalar scalar = Scalar(numbers[index]);
        std::memcpy(bytes.data() + index * sizeof(Scalar), &scalar, sizeof(Scalar));
    }
    return value;
}

template <typename Compute>
nb::object Calculate(nb::handle value_class, ScalarType scalar_type, Compute&& compute)
{
    return VisitScalarType(scalar_type, [&](auto scalar) -> nb::object {
        using Scalar = decltype(scalar);
        const std::optional<Numbers<Scalar>> numbers = compute(scalar);
        if (!numbers)
            return nb::not_implemented();
        return MakeValue<Scalar>(value_class, *numbers);
    });
}

template <typename Scalar>
std::optional<Number<Scalar>> ToNumber(nb::handle other)
{
    Number<Scalar> number{};
    if (!nb::try_cast(other, number))
        return std::nullopt;
    return number;
}

template <typename Operation>
nb::object CombineValues(nb::handle self, nb::handle other, Operation operation)
{
    if (!other.type().is(self.type()))
        return nb::not_implemented();

    return Calculate(self.type(), FindDtype(self).scalar_type, [&](auto scalar) {
        using Scalar = decltype(scalar);
        Numbers<Scalar> numbers = ReadNumbers<Scalar>(self);
        const Numbers<Scalar> others = ReadNumbers<Scalar>(other);
        for (size_t index = 0; index < numbers.size(); ++index)
            numbers[index] = static_cast<Number<Scalar>>(operation(numbers[index], others[index]));
        return std::optional(numbers);
    });
}

template <typename Operation>
nb::object ApplyNumber(nb::handle self, nb::handle other, Operation operation)
{
    return Calculate(
        self.type(),
        FindDtype(self).scalar_type,
        [&](auto scalar) -> std::optional<Numbers<decltype(scalar)>> {
            using Scalar = decltype(scalar);
            const std::optional<Number<Scalar>> number = ToNumber<Scalar>(other);
            if (!number)
                return std::nullopt;

            Numbers<Scalar> numbers = ReadNumbers<Scalar>(self);
            for (Number<Scalar>& component : numbers)
                component = static_cast<Number<Scalar>>(operation(component, *number));
            return numbers;
        }
    );
}

[[noreturn]] void RaiseZeroDivision()
{
    PyErr_SetString(PyExc_ZeroDivisionError, "Values can't be divided by zero");
    throw nb::python_error();
}

template <typename T>
bool OverflowsOnDivision(T dividend, T divisor)
{
    if constexpr (std::is_signed_v<T> && std::is_integral_v<T>)
        return dividend == std::numeric_limits<T>::min() && divisor == T(-1);
    else
        return false;
}

template <typename T>
T Divide(T dividend, T divisor)
{
    if (divisor == T(0))
        RaiseZeroDivision();
    if (OverflowsOnDivision(dividend, divisor))
        return dividend;
    return static_cast<T>(dividend / divisor);
}

template <typename T>
T Remainder(T dividend, T divisor)
{
    if (divisor == T(0))
        RaiseZeroDivision();
    if (OverflowsOnDivision(dividend, divisor))
        return T(0);
    if constexpr (std::is_floating_point_v<T>)
        return std::fmod(dividend, divisor);
    else
        return static_cast<T>(dividend % divisor);
}

struct MatrixShape {
    int32_t rows;
    int32_t columns;
};

template <typename T>
std::vector<T> MultiplyMatrices(
    const std::vector<T>& left,
    MatrixShape left_shape,
    const std::vector<T>& right,
    int32_t right_columns
)
{
    std::vector<T> product(left_shape.rows * right_columns, T(0));
    for (int32_t row = 0; row < left_shape.rows; ++row)
    {
        for (int32_t column = 0; column < right_columns; ++column)
        {
            T& sum = product[row * right_columns + column];
            for (int32_t inner = 0; inner < left_shape.columns; ++inner)
                sum = static_cast<T>(
                    sum +
                    left[row * left_shape.columns + inner] * right[inner * right_columns + column]
                );
        }
    }
    return product;
}

MatrixShape MeasureMatrix(nb::handle value)
{
    const DataType dtype = FindDtype(value);
    if (dtype.kind == ElementKind::Matrix)
        return {dtype.rows, dtype.columns};
    if (dtype.kind == ElementKind::Vector)
        return {dtype.rows, 1};
    throw ArgumentError("Only vectors and matrices take part in matrix products");
}

nb::object MultiplyMatrix(nb::handle left, nb::handle right)
{
    const DataType dtype = FindDtype(left);
    const MatrixShape left_shape = MeasureMatrix(left);
    const MatrixShape right_shape = MeasureMatrix(right);
    const bool fits =
        FindDtype(right).scalar_type == dtype.scalar_type && left_shape.columns == right_shape.rows;
    if (!fits)
        throw ArgumentError("{} @ {} doesn't fit", NameClass(left), NameClass(right));

    const bool gives_vector = FindDtype(right).kind == ElementKind::Vector;
    const DataType product =
        gives_vector ? DescribeVector(left_shape.rows, dtype.scalar_type)
                     : DescribeMatrix(left_shape.rows, right_shape.columns, dtype.scalar_type);

    return Calculate(FindDtypeClass(product), dtype.scalar_type, [&](auto scalar) {
        using Scalar = decltype(scalar);
        return std::optional(MultiplyMatrices(
            ReadNumbers<Scalar>(left), left_shape, ReadNumbers<Scalar>(right), right_shape.columns
        ));
    });
}

nb::object MultiplyRowVector(nb::handle matrix, nb::handle vector)
{
    const DataType dtype = FindDtype(vector);
    const MatrixShape row = {1, dtype.rows};
    const MatrixShape matrix_shape = MeasureMatrix(matrix);
    const bool fits =
        FindDtype(matrix).scalar_type == dtype.scalar_type && row.columns == matrix_shape.rows;
    if (!fits)
        throw ArgumentError("{} @ {} doesn't fit", NameClass(vector), NameClass(matrix));

    const DataType product = DescribeVector(matrix_shape.columns, dtype.scalar_type);
    return Calculate(FindDtypeClass(product), dtype.scalar_type, [&](auto scalar) {
        using Scalar = decltype(scalar);
        return std::optional(MultiplyMatrices(
            ReadNumbers<Scalar>(vector), row, ReadNumbers<Scalar>(matrix), matrix_shape.columns
        ));
    });
}

template <typename T>
std::array<T, 3> Cross(const T* a, const T* b)
{
    return {a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]};
}

template <typename T>
T Dot(const T* a, const T* b)
{
    return a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
}

template <typename T>
std::array<T, 4> MultiplyQuaternions(const T* a, const T* b)
{
    constexpr int w = 3;
    const std::array<T, 3> cross = Cross(a, b);
    return {
        a[w] * b[0] + b[w] * a[0] + cross[0],
        a[w] * b[1] + b[w] * a[1] + cross[1],
        a[w] * b[2] + b[w] * a[2] + cross[2],
        a[w] * b[w] - Dot(a, b)
    };
}

template <typename T>
std::array<T, 3> RotateVector(const T* rotation, const T* vector)
{
    constexpr int w = 3;
    const T scale = T(2) * rotation[w] * rotation[w] - T(1);
    const T twice_w = T(2) * rotation[w];
    const T twice_dot = T(2) * Dot(rotation, vector);
    const std::array<T, 3> cross = Cross(rotation, vector);

    std::array<T, 3> rotated;
    for (int axis = 0; axis < 3; ++axis)
        rotated[axis] = vector[axis] * scale + cross[axis] * twice_w + rotation[axis] * twice_dot;
    return rotated;
}

template <typename T>
std::vector<T> ComposeTransforms(const T* a, const T* b)
{
    constexpr int rotation = 3;
    const std::array<T, 3> moved = RotateVector(a + rotation, b);
    const std::array<T, 4> turned = MultiplyQuaternions(a + rotation, b + rotation);
    return {
        moved[0] + a[0],
        moved[1] + a[1],
        moved[2] + a[2],
        turned[0],
        turned[1],
        turned[2],
        turned[3]
    };
}

template <typename Product>
nb::object MultiplySameClass(nb::handle self, nb::handle other, Product product)
{
    if (!other.type().is(self.type()))
        throw nb::next_overload();

    return Calculate(
        self.type(),
        FindDtype(self).scalar_type,
        [&](auto scalar) -> std::optional<Numbers<decltype(scalar)>> {
            using Scalar = decltype(scalar);
            if constexpr (std::is_floating_point_v<Number<Scalar>>)
            {
                const Numbers<Scalar> left = ReadNumbers<Scalar>(self);
                const Numbers<Scalar> right = ReadNumbers<Scalar>(other);
                const auto result = product(left.data(), right.data());
                return Numbers<Scalar>(result.begin(), result.end());
            }
            else
                return std::nullopt;
        }
    );
}

void BindComponentArithmetic(nb::handle family)
{
    nb::cpp_function_def(
        [](nb::handle self, nb::handle other) {
            return CombineValues(self, other, [](auto a, auto b) { return a + b; });
        },
        nb::scope(family),
        nb::name("__add__"),
        nb::is_method(),
        nb::sig("def __add__(self, other: typing.Self, /) -> typing.Self")
    );
    nb::cpp_function_def(
        [](nb::handle self, nb::handle other) {
            return CombineValues(self, other, [](auto a, auto b) { return a - b; });
        },
        nb::scope(family),
        nb::name("__sub__"),
        nb::is_method(),
        nb::sig("def __sub__(self, other: typing.Self, /) -> typing.Self")
    );
    nb::cpp_function_def(
        [](nb::handle self) {
            return CombineValues(self, self, [](auto a, auto) {
                if constexpr (std::is_unsigned_v<decltype(a)>)
                    return decltype(a)(0) - a;
                else
                    return -a;
            });
        },
        nb::scope(family),
        nb::name("__neg__"),
        nb::is_method(),
        nb::sig("def __neg__(self) -> typing.Self")
    );
    nb::cpp_function_def(
        [](nb::handle self) { return CombineValues(self, self, [](auto a, auto) { return a; }); },
        nb::scope(family),
        nb::name("__pos__"),
        nb::is_method(),
        nb::sig("def __pos__(self) -> typing.Self")
    );
}

void BindScaling(nb::handle family, const std::string& number)
{
    const std::string mul = "def __mul__(self, other: " + number + ", /) -> typing.Self";
    const std::string rmul = "def __rmul__(self, other: " + number + ", /) -> typing.Self";
    const std::string truediv = "def __truediv__(self, other: " + number + ", /) -> typing.Self";
    const std::string rtruediv = "def __rtruediv__(self, other: " + number + ", /) -> typing.Self";

    nb::cpp_function_def(
        [](nb::handle self, nb::handle other) {
            return ApplyNumber(self, other, [](auto a, auto b) { return a * b; });
        },
        nb::scope(family),
        nb::name("__mul__"),
        nb::is_method(),
        nb::sig(mul.c_str())
    );
    nb::cpp_function_def(
        [](nb::handle self, nb::handle other) {
            return ApplyNumber(self, other, [](auto a, auto b) { return b * a; });
        },
        nb::scope(family),
        nb::name("__rmul__"),
        nb::is_method(),
        nb::sig(rmul.c_str())
    );
    nb::cpp_function_def(
        [](nb::handle self, nb::handle other) {
            return ApplyNumber(self, other, [](auto a, auto b) { return Divide(a, b); });
        },
        nb::scope(family),
        nb::name("__truediv__"),
        nb::is_method(),
        nb::sig(truediv.c_str())
    );
    nb::cpp_function_def(
        [](nb::handle self, nb::handle other) {
            return ApplyNumber(self, other, [](auto a, auto b) { return Divide(b, a); });
        },
        nb::scope(family),
        nb::name("__rtruediv__"),
        nb::is_method(),
        nb::sig(rtruediv.c_str())
    );
}

void BindRemainder(nb::handle family)
{
    nb::cpp_function_def(
        [](nb::handle self, nb::handle other) {
            return ApplyNumber(self, other, [](auto a, auto b) { return Remainder(a, b); });
        },
        nb::scope(family),
        nb::name("__mod__"),
        nb::is_method(),
        nb::sig("def __mod__(self, other: typing.SupportsIndex, /) -> typing.Self")
    );
}

template <typename Product>
void BindSameClassProduct(nb::handle family, Product product)
{
    nb::cpp_function_def(
        [product](nb::handle self, nb::handle other) {
            return MultiplySameClass(self, other, product);
        },
        nb::scope(family),
        nb::name("__mul__"),
        nb::is_method(),
        nb::sig("def __mul__(self, other: typing.Self, /) -> typing.Self")
    );
}

void BindMatrixProducts(nb::handle matrix)
{
    for (const char* name : {"__mul__", "__matmul__"})
    {
        const std::string by_matrix =
            std::string("def ") + name + "(self, other: FloatMatrix, /) -> FloatMatrix";
        const std::string by_vector =
            std::string("def ") + name + "(self, other: FloatVector, /) -> FloatVector";
        nb::cpp_function_def(
            [](nb::handle self, nb::handle_t<FloatMatrix> other) {
                return MultiplyMatrix(self, other);
            },
            nb::scope(matrix),
            nb::name(name),
            nb::is_method(),
            nb::sig(by_matrix.c_str())
        );
        nb::cpp_function_def(
            [](nb::handle self, nb::handle_t<FloatVector> other) {
                return MultiplyMatrix(self, other);
            },
            nb::scope(matrix),
            nb::name(name),
            nb::is_method(),
            nb::sig(by_vector.c_str())
        );
    }

    nb::cpp_function_def(
        [](nb::handle self, nb::handle_t<FloatVector> other) {
            return MultiplyRowVector(self, other);
        },
        nb::scope(matrix),
        nb::name("__rmatmul__"),
        nb::is_method(),
        nb::sig("def __rmatmul__(self, other: FloatVector, /) -> FloatVector")
    );
}

nb::object ToOperand(nb::handle other)
{
    const bool is_scalar = nb::isinstance<FloatScalar>(other) || nb::isinstance<IntScalar>(other) ||
                           nb::isinstance<BoolScalar>(other);
    return is_scalar ? ToList(other) : nb::borrow(other);
}

struct ScalarTyping {
    std::string number;
    std::string operand;
};

void BindScalarArithmetic(nb::handle family, const ScalarTyping& typing)
{
    const nb::module_ operators = nb::module_::import_("operator");
    for (const std::string operation : {"add", "sub", "mul", "truediv"})
    {
        const bool is_division = operation == "truediv";
        const std::string result_type = is_division ? "float" : typing.number;
        const std::string operand_type = is_division ? "typing.SupportsFloat" : typing.operand;
        const std::string method = "__" + operation + "__";
        const std::string reflected = "__r" + operation + "__";
        const std::string method_signature =
            "def " + method + "(self, other: " + operand_type + ", /) -> " + result_type;
        const std::string reflected_signature =
            "def " + reflected + "(self, other: " + operand_type + ", /) -> " + result_type;
        const nb::object apply = operators.attr(operation.c_str());

        nb::cpp_function_def(
            [apply](nb::handle self, nb::handle other) {
                return apply(ToList(self), ToOperand(other));
            },
            nb::scope(family),
            nb::name(method.c_str()),
            nb::is_method(),
            nb::sig(method_signature.c_str())
        );
        nb::cpp_function_def(
            [apply](nb::handle self, nb::handle other) {
                return apply(ToOperand(other), ToList(self));
            },
            nb::scope(family),
            nb::name(reflected.c_str()),
            nb::is_method(),
            nb::sig(reflected_signature.c_str())
        );
    }

    const std::string negative = "def __neg__(self) -> " + typing.number;
    nb::cpp_function_def(
        [](nb::handle self) { return -ToList(self); },
        nb::scope(family),
        nb::name("__neg__"),
        nb::is_method(),
        nb::sig(negative.c_str())
    );
}

}  // namespace

void BindValueArithmetic(nb::module_& values)
{
    BindScalarArithmetic(values.attr("FloatScalar"), {"float", "typing.SupportsFloat"});
    BindScalarArithmetic(values.attr("IntScalar"), {"int", "typing.SupportsIndex"});

    for (const char* family :
         {"FloatVector", "IntVector", "FloatQuaternion", "FloatTransform", "FloatMatrix"})
        BindComponentArithmetic(values.attr(family));

    BindSameClassProduct(values.attr("FloatQuaternion"), [](const auto* a, const auto* b) {
        return MultiplyQuaternions(a, b);
    });
    BindSameClassProduct(values.attr("FloatTransform"), [](const auto* a, const auto* b) {
        return ComposeTransforms(a, b);
    });
    BindMatrixProducts(values.attr("FloatMatrix"));

    for (const char* family : {"FloatVector", "FloatQuaternion", "FloatTransform", "FloatMatrix"})
        BindScaling(values.attr(family), "typing.SupportsFloat");
    BindScaling(values.attr("IntVector"), "typing.SupportsIndex");
    BindRemainder(values.attr("IntVector"));
}

}  // namespace chrono_compute::python

// SPDX-License-Identifier: BSD-3-Clause

#include <variant>

#include <nanobind/nanobind.h>
#include <nanobind/stl/pair.h>
#include <nanobind/stl/variant.h>

#include "bindings.h"
#include "chrono_compute/runtime/core/Error.h"
#include "chrono_compute/runtime/types/Matrix.h"
#include "chrono_compute/runtime/types/Quaternion.h"
#include "chrono_compute/runtime/types/Transform.h"
#include "chrono_compute/runtime/types/Vector.h"

namespace nb = nanobind;
using namespace nb::literals;

namespace chrono_compute::python {

namespace {

template <typename T, int N>
void BindVectorMath(nb::module_& module)
{
    using V = Vector<T, N>;
    module.def("dot", [](const V& a, const V& b) { return Dot(a, b); }, "a"_a, "b"_a);
    module.def("length", [](const V& v) { return Length(v); }, "v"_a);
    module.def("normalize", [](const V& v) { return Normalize(v); }, "v"_a);
    module.def(
        "lerp", [](const V& a, const V& b, T t) { return Lerp(a, b, t); }, "a"_a, "b"_a, "t"_a
    );
    module.def("min", [](const V& a, const V& b) { return Min(a, b); }, "a"_a, "b"_a);
    module.def("max", [](const V& a, const V& b) { return Max(a, b); }, "a"_a, "b"_a);
}

template <typename T>
void BindQuaternionMath(nb::module_& module)
{
    using Q = Quaternion<T>;
    using V = Vector<T, 3>;
    module.def("quat_dot", [](const Q& a, const Q& b) { return QuatDot(a, b); }, "a"_a, "b"_a);
    module.def("quat_inverse", [](const Q& q) { return QuatInverse(q); }, "q"_a);
    module.def("quat_normalize", [](const Q& q) { return QuatNormalize(q); }, "q"_a);
    module.def(
        "quat_rotate", [](const Q& q, const V& v) { return QuatRotate(q, v); }, "q"_a, "v"_a
    );
    module.def(
        "quat_rotate_inverse",
        [](const Q& q, const V& v) { return QuatRotateInverse(q, v); },
        "q"_a,
        "v"_a
    );
    module.def(
        "quat_from_axis_angle",
        [](const V& axis, T angle) { return QuatFromAxisAngle(axis, angle); },
        "axis"_a,
        "angle"_a
    );
    module.def(
        "quat_to_axis_angle",
        [](const Q& q) {
            const AxisAngle<T> turn = QuatToAxisAngle(q);
            return std::pair(turn.axis, turn.angle);
        },
        "q"_a
    );
    module.def(
        "quat_slerp",
        [](const Q& a, const Q& b, T t) { return QuatSlerp(a, b, t); },
        "a"_a,
        "b"_a,
        "t"_a
    );
    module.def("quat_to_matrix", [](const Q& q) { return QuatToMatrix(q); }, "q"_a);
    module.def(
        "quat_from_matrix", [](const Matrix<T, 3, 3>& m) { return QuatFromMatrix(m); }, "m"_a
    );
    module.def(
        "quat_from_rpy",
        [](const V& roll_pitch_yaw) { return QuatFromRpy(roll_pitch_yaw); },
        "roll_pitch_yaw"_a
    );
    module.def("quat_to_rpy", [](const Q& q) { return QuatToRpy(q); }, "q"_a);
}

template <typename T>
void BindTransformMath(nb::module_& module)
{
    using Pose = Transformation<T>;
    using V = Vector<T, 3>;
    module.def(
        "transform_point",
        [](const Pose& t, const V& point) { return TransformPoint(t, point); },
        "t"_a,
        "point"_a
    );
    module.def(
        "transform_vector",
        [](const Pose& t, const V& vector) { return TransformVector(t, vector); },
        "t"_a,
        "vector"_a
    );
    module.def("transform_inverse", [](const Pose& t) { return TransformInverse(t); }, "t"_a);
    module.def("transform_to_matrix", [](const Pose& t) { return TransformToMatrix(t); }, "t"_a);
    module.def(
        "transform_from_matrix",
        [](const Matrix<T, 4, 4>& m) { return TransformFromMatrix(m); },
        "m"_a
    );
}

template <typename T>
void BindMathForScalar(nb::module_& module)
{
    using V = Vector<T, 3>;
    BindVectorMath<T, 2>(module);
    BindVectorMath<T, 3>(module);
    BindVectorMath<T, 4>(module);
    module.def("cross", [](const V& a, const V& b) { return Cross(a, b); }, "a"_a, "b"_a);
    module.def("degrees", [](const V& radians) { return Degrees(radians); }, "radians"_a);
    module.def("radians", [](const V& degrees) { return Radians(degrees); }, "degrees"_a);
    BindQuaternionMath<T>(module);
    BindTransformMath<T>(module);
}

bool ChoosesDoubles(const DataType& dtype)
{
    if (dtype == dtype_for<double>)
        return true;
    if (dtype == dtype_for<float>)
        return false;
    throw ArgumentError("Identities are made of float32 or float64, not {}", dtype.GetName());
}

}  // namespace

void BindMath(nb::module_& module)
{
    module.def("degrees", [](double radians) { return Degrees(radians); }, "radians"_a);
    module.def("radians", [](double degrees) { return Radians(degrees); }, "degrees"_a);
    module.def(
        "lerp", [](double a, double b, double t) { return Lerp(a, b, t); }, "a"_a, "b"_a, "t"_a
    );

    BindMathForScalar<float>(module);
    BindMathForScalar<double>(module);

    module.def(
        "quat_identity",
        [](const DtypeArgument& dtype) -> std::variant<Quat, Quatd> {
            if (ChoosesDoubles(dtype))
                return QuatIdentity<double>();
            return QuatIdentity();
        },
        "dtype"_a = dtype_for<float>
    );
    module.def(
        "transform_identity",
        [](const DtypeArgument& dtype) -> std::variant<Transform, Transformd> {
            if (ChoosesDoubles(dtype))
                return TransformIdentity<double>();
            return TransformIdentity();
        },
        "dtype"_a = dtype_for<float>
    );
}

}  // namespace chrono_compute::python

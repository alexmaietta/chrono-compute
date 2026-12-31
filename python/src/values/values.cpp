// SPDX-License-Identifier: BSD-3-Clause

#include <cstddef>
#include <cstdint>
#include <cstring>
#include <optional>
#include <string>
#include <type_traits>
#include <utility>
#include <vector>

#include <nanobind/nanobind.h>
#include <nanobind/stl/pair.h>
#include <nanobind/stl/string.h>

#include "array/host_values.h"
#include "bindings.h"
#include "chrono_compute/runtime/core/Error.h"
#include "chrono_compute/runtime/types/DataType.h"
#include "values/values.h"

namespace nb = nanobind;
using namespace nb::literals;

namespace chrono_compute::python {

std::string NameClass(nb::handle self)
{
    return nb::cast<std::string>(self.type().attr("__name__"));
}

DataType FindDtype(nb::handle self)
{
    const nb::handle type = self.type();
    if (!nb::hasattr(type, "dtype"))
        throw ArgumentError(
            "{} is a base of value types, make one of its classes", NameClass(self)
        );
    return nb::cast<DataType>(type.attr("dtype"));
}

namespace {

bool ToBool(nb::handle component)
{
    bool flag = false;
    if (nb::try_cast(component, flag))
        return flag;
    return nb::cast<int64_t>(component) != 0;
}

template <typename Scalar>
Scalar ToScalar(nb::handle component)
{
    if constexpr (std::is_same_v<Scalar, Bool>)
        return Bool(ToBool(component));
    else if constexpr (std::is_same_v<Scalar, Half> || std::is_same_v<Scalar, BFloat16>)
        return Scalar(nb::cast<float>(component));
    else
        return nb::cast<Scalar>(component);
}

}  // namespace

void WriteComponent(Value& value, nb::handle self, int32_t index, nb::handle component)
{
    const DataType dtype = FindDtype(self);
    try
    {
        VisitScalarType(dtype.scalar_type, [&](auto scalar) {
            using Scalar = decltype(scalar);
            const Scalar converted = ToScalar<Scalar>(component);
            std::memcpy(value.bytes.data() + index * sizeof(Scalar), &converted, sizeof(Scalar));
        });
    }
    catch (const nb::cast_error&)
    {
        throw ArgumentError(
            "{} can't hold {} in its {} components",
            NameClass(self),
            nb::cast<std::string>(nb::repr(component)),
            DataType{dtype.scalar_type}.GetName()
        );
    }
}

nb::list FlattenComponents(nb::handle arguments)
{
    const nb::module_ numpy = nb::module_::import_("numpy");
    nb::list components;
    for (nb::handle argument : arguments)
        components.extend(numpy.attr("asarray")(argument, "dtype"_a = "object").attr("ravel")());
    return components;
}

void WriteComponents(
    Value& value,
    nb::handle self,
    const ComponentSpan& span,
    const nb::list& components
)
{
    const auto given = static_cast<int32_t>(components.size());
    if (given != 1 && given != span.length)
        throw ArgumentError(
            "{} takes {} components, or one to fill them all, not {}",
            span.target,
            span.length,
            given
        );

    for (int32_t index = 0; index < span.length; ++index)
        WriteComponent(value, self, span.offset + index, components[given == 1 ? 0 : index]);
}

nb::object ToArray(nb::handle self)
{
    const Value& value = nb::cast<const Value&>(self);
    const DataType dtype = FindDtype(self);
    const nb::bytes bytes(value.bytes.data(), value.bytes.size());

    const nb::object stored = nb::module_::import_("numpy").attr("frombuffer")(
        bytes, "dtype"_a = DescribeStoredDtype(dtype)
    );
    return DecodeElements(stored, dtype)
        .attr("reshape")(nb::tuple(nb::cast(dtype.GetShape())))
        .attr("copy")();
}

nb::object ToList(nb::handle self)
{
    return ToArray(self).attr("tolist")();
}

namespace {

void Construct(Value& value, nb::handle self, nb::handle arguments)
{
    const DataType dtype = FindDtype(self);
    value.bytes.assign(dtype.GetSize(), std::byte{0});

    nb::list components = FlattenComponents(arguments);
    const bool has_only_position = dtype.kind == ElementKind::Transform && components.size() == 3;
    if (has_only_position)
        components.extend(nb::make_tuple(0, 0, 0, 1));
    if (components.size() != 0)
    {
        WriteComponents(value, self, {NameClass(self), 0, dtype.GetComponentCount()}, components);
        return;
    }

    constexpr int32_t rotation_w = 6;
    if (dtype.kind == ElementKind::Transform)
        WriteComponent(value, self, rotation_w, nb::int_(1));
}

int32_t NormalizeIndex(nb::handle self, int64_t index, int32_t length)
{
    const int64_t normalized = index < 0 ? index + length : index;
    if (normalized < 0 || normalized >= length)
        throw IndexError("{} has {} entries, not an index {}", NameClass(self), length, index);
    return static_cast<int32_t>(normalized);
}

std::pair<int32_t, int32_t> NormalizeCell(nb::handle self, const std::pair<int64_t, int64_t>& cell)
{
    const DataType dtype = FindDtype(self);
    return {
        NormalizeIndex(self, cell.first, dtype.rows),
        NormalizeIndex(self, cell.second, dtype.columns)
    };
}

nb::object ReadRow(nb::handle self, int64_t row)
{
    const DataType dtype = FindDtype(self);
    const nb::object rows = ToList(self);
    const nb::object vector = FindDtypeClass(DescribeVector(dtype.columns, dtype.scalar_type));
    return vector(rows[nb::int_(NormalizeIndex(self, row, dtype.rows))]);
}

nb::list ReadRows(nb::handle self)
{
    nb::list rows;
    for (int32_t row = 0; row < FindDtype(self).rows; ++row)
        rows.append(ReadRow(self, row));
    return rows;
}

nb::str FindFieldName(nb::handle self)
{
    const Value& value = nb::cast<const Value&>(self);
    if (value.field_name.empty())
        throw ArgumentError(
            "This {} isn't a class field, so instances can't read or assign it", NameClass(self)
        );
    return nb::str(value.field_name.c_str());
}

nb::dict FindFields(nb::handle instance)
{
    return nb::borrow<nb::dict>(instance.attr("__dict__"));
}

void BindValueType(nb::module_& values)
{
    nb::class_<Value>(values, "ValueType")
        .def(
            "__set_name__",
            [](Value& value, nb::handle, const std::string& name) { value.field_name = name; },
            nb::sig("def __set_name__(self, owner: type, name: str, /) -> None")
        )
        .def(
            "__array__",
            [](nb::handle self, nb::handle dtype, nb::handle) {
                const nb::object array = ToArray(self);
                return dtype.is_none() ? array : array.attr("astype")(dtype);
            },
            "dtype"_a = nb::none(),
            "copy"_a = nb::none(),
            nb::sig(
                "def __array__(self, dtype: object = None, copy: bool | None = None) -> "
                "numpy.typing.NDArray[typing.Any]"
            )
        )
        .def(
            "__eq__",
            [](nb::handle self, nb::handle other) {
                const nb::object numpy = nb::module_::import_("numpy");
                return nb::cast<bool>(numpy.attr("array_equal")(ToArray(self), other));
            },
            nb::sig("def __eq__(self, other: object, /) -> bool")
        )
        .def(
            "__hash__",
            [](nb::handle self) -> Py_hash_t {
                throw nb::type_error(("unhashable type: '" + NameClass(self) + "'").c_str());
            }
        )
        .def(
            "__reduce__",
            [](nb::handle self) {
                return nb::make_tuple(self.type(), nb::make_tuple(ToList(self)));
            },
            nb::sig("def __reduce__(self) -> tuple[type, tuple[object, ...]]")
        )
        .def("__repr__", [](nb::handle self) {
            return NameClass(self) + "(" + nb::cast<std::string>(nb::repr(ToList(self))) + ")";
        });
}

template <typename Base>
nb::class_<Base, Value> BindScalar(
    nb::module_& values,
    const char* name,
    const std::string& type,
    const std::string& zero
)
{
    const std::string init_signature =
        "def __init__(self, value: " + type + " = " + zero + ") -> None";
    const std::string getter_signature = "def value(self) -> " + type;
    const std::string setter_signature = "def value(self, value: " + type + ", /) -> None";
    const std::string get_signature =
        "def __get__(self, instance: object, owner: type | None = None, /) -> " + type;
    const std::string set_signature =
        "def __set__(self, instance: object, value: " + type + ", /) -> None";

    return nb::class_<Base, Value>(values, name)
        .def(
            "__init__",
            [](nb::pointer_and_handle<Base> self, nb::handle value) {
                new (self.p) Base{};
                Construct(*self.p, self.h, nb::make_tuple(value));
            },
            "value"_a = 0,
            nb::sig(init_signature.c_str())
        )
        .def_prop_rw(
            "value",
            [](nb::handle self) { return ToList(self); },
            [](nb::handle self, nb::handle value) {
                WriteComponent(nb::cast<Value&>(self), self, 0, value);
            },
            nb::for_getter(nb::sig(getter_signature.c_str())),
            nb::for_setter(nb::sig(setter_signature.c_str()))
        )
        .def(
            "__get__",
            [](nb::handle self, nb::none, nb::handle) { return nb::borrow(self); },
            "instance"_a.none(),
            "owner"_a.none() = nb::none(),
            nb::sig(
                "def __get__(self, instance: None, owner: type | None = None, /) -> typing.Self"
            )
        )
        .def(
            "__get__",
            [](nb::handle self, nb::handle instance, nb::handle) -> nb::object {
                const nb::str name = FindFieldName(self);
                const nb::dict fields = FindFields(instance);
                return fields.contains(name) ? nb::object(fields[name]) : ToList(self);
            },
            "instance"_a,
            "owner"_a.none() = nb::none(),
            nb::sig(get_signature.c_str())
        )
        .def(
            "__set__",
            [](nb::handle self, nb::handle instance, nb::handle value) {
                FindFields(instance)[FindFieldName(self)] = self.type()(value).attr("value");
            },
            nb::sig(set_signature.c_str())
        );
}

template <typename Base>
nb::class_<Base, Value> BindComposite(nb::module_& values, const char* name)
{
    return nb::class_<Base, Value>(values, name)
        .def(
            "__init__",
            [](nb::pointer_and_handle<Base> self, const nb::args& components) {
                new (self.p) Base{};
                Construct(*self.p, self.h, components);
            },
            nb::sig("def __init__(self, *components: numpy.typing.ArrayLike) -> None")
        )
        .def(
            "__get__",
            [](nb::handle self, nb::handle instance, nb::handle) -> nb::object {
                if (instance.is_none())
                    return nb::borrow(self);

                const nb::str name = FindFieldName(self);
                nb::dict fields = FindFields(instance);
                if (!fields.contains(name))
                    fields[name] = self.type()(self);
                return fields[name];
            },
            "instance"_a.none(),
            "owner"_a.none() = nb::none(),
            nb::sig(
                "def __get__(self, instance: object, owner: type | None = None, /) -> "
                "typing.Self"
            )
        )
        .def(
            "__set__",
            [](nb::handle self, nb::handle instance, nb::handle value) {
                FindFields(instance)[FindFieldName(self)] = self.type()(value);
            },
            nb::sig("def __set__(self, instance: object, value: numpy.typing.ArrayLike, /) -> None")
        )
        .def("__len__", [](nb::handle self) { return FindDtype(self).rows; });
}

template <typename Base>
void BindVector(nb::module_& values, const char* name, const std::string& component)
{
    const std::string getitem_signature = "def __getitem__(self, index: int, /) -> " + component;
    const std::string setitem_signature =
        "def __setitem__(self, index: int, value: " + component + ", /) -> None";
    const std::string iter_signature =
        "def __iter__(self) -> collections.abc.Iterator[" + component + "]";
    const std::string tolist_signature = "def tolist(self) -> list[" + component + "]";

    BindComposite<Base>(values, name)
        .def(
            "__getitem__",
            [](nb::handle self, int64_t index) -> nb::object {
                return ToList(self)[NormalizeIndex(self, index, FindDtype(self).rows)];
            },
            nb::sig(getitem_signature.c_str())
        )
        .def(
            "__setitem__",
            [](nb::handle self, int64_t index, nb::handle component) {
                const int32_t normalized = NormalizeIndex(self, index, FindDtype(self).rows);
                WriteComponent(nb::cast<Value&>(self), self, normalized, component);
            },
            nb::sig(setitem_signature.c_str())
        )
        .def(
            "__iter__",
            [](nb::handle self) { return nb::iter(ToList(self)); },
            nb::sig(iter_signature.c_str())
        )
        .def(
            "tolist",
            [](nb::handle self) { return ToList(self); },
            nb::sig(tolist_signature.c_str())
        );
}

void BindMatrix(nb::module_& values)
{
    BindComposite<FloatMatrix>(values, "FloatMatrix")
        .def(
            "__getitem__",
            [](nb::handle self, int64_t row) { return ReadRow(self, row); },
            nb::sig("def __getitem__(self, index: int, /) -> FloatVector")
        )
        .def(
            "__getitem__",
            [](nb::handle self, const std::pair<int64_t, int64_t>& cell) {
                const auto [row, column] = NormalizeCell(self, cell);
                return ToArray(self).attr("item")(row, column);
            },
            nb::sig("def __getitem__(self, index: tuple[int, int], /) -> float")
        )
        .def(
            "__setitem__",
            [](nb::handle self, int64_t row, nb::handle source) {
                const DataType dtype = FindDtype(self);
                const int32_t normalized = NormalizeIndex(self, row, dtype.rows);
                const ComponentSpan span = {
                    "A " + NameClass(self) + " row", normalized * dtype.columns, dtype.columns
                };
                WriteComponents(
                    nb::cast<Value&>(self), self, span, FlattenComponents(nb::make_tuple(source))
                );
            },
            nb::sig("def __setitem__(self, index: int, value: numpy.typing.ArrayLike, /) -> None")
        )
        .def(
            "__setitem__",
            [](nb::handle self, const std::pair<int64_t, int64_t>& cell, nb::handle component) {
                const auto [row, column] = NormalizeCell(self, cell);
                const int32_t index = row * FindDtype(self).columns + column;
                WriteComponent(nb::cast<Value&>(self), self, index, component);
            },
            nb::sig("def __setitem__(self, index: tuple[int, int], value: float, /) -> None")
        )
        .def(
            "__iter__",
            [](nb::handle self) { return nb::iter(ReadRows(self)); },
            nb::sig("def __iter__(self) -> collections.abc.Iterator[FloatVector]")
        )
        .def(
            "tolist",
            [](nb::handle self) { return ToList(self); },
            nb::sig("def tolist(self) -> list[list[float]]")
        );
}

}  // namespace

void BindValues(nb::module_& module)
{
    nb::module_ values = module.def_submodule("_values");
    BindValueType(values);

    BindScalar<FloatScalar>(values, "FloatScalar", "float", "0.0")
        .def("__float__", [](nb::handle self) { return nb::cast<double>(ToList(self)); });
    BindScalar<IntScalar>(values, "IntScalar", "int", "0")
        .def("__int__", [](nb::handle self) { return nb::int_(ToList(self)); })
        .def("__index__", [](nb::handle self) { return nb::int_(ToList(self)); });
    BindScalar<BoolScalar>(values, "BoolScalar", "bool", "False")
        .def("__bool__", [](nb::handle self) { return nb::cast<bool>(ToList(self)); });

    BindVector<FloatVector>(values, "FloatVector", "float");
    BindVector<IntVector>(values, "IntVector", "int");
    BindVector<FloatQuaternion>(values, "FloatQuaternion", "float");
    BindVector<FloatTransform>(values, "FloatTransform", "float");
    BindMatrix(values);
    BindValueArithmetic(values);

    nb::module_ types = module.def_submodule("_types");
    BindValueClasses(types, values);
}

}  // namespace chrono_compute::python

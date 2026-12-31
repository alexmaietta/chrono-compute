// SPDX-License-Identifier: BSD-3-Clause

#pragma once

#include <string>
#include <utility>

#include <nanobind/nanobind.h>
#include <nanobind/stl/string.h>

namespace chrono_compute::python {

template <typename T>
struct Live : T {
    nanobind::object read;
    nanobind::object write;
};

template <typename T>
nanobind::object MakeLive(const T& value, nanobind::object read, nanobind::object write)
{
    return nanobind::cast(Live<T>{value, std::move(read), std::move(write)});
}

template <typename T>
nanobind::object ReadLive(nanobind::handle owner, const char* name, const T& value)
{
    const nanobind::object partial = nanobind::module_::import_("functools").attr("partial");
    const nanobind::module_ builtins = nanobind::module_::import_("builtins");
    return MakeLive(
        value,
        partial(builtins.attr("getattr"), owner, name),
        partial(builtins.attr("setattr"), owner, name)
    );
}

template <typename T, typename Change>
void Edit(nanobind::handle self, const Change& change)
{
    if (!nanobind::isinstance<Live<T>>(self))
    {
        change(nanobind::cast<T&>(self));
        return;
    }

    auto& live = nanobind::cast<Live<T>&>(self);
    const nanobind::object current = live.read();
    if (!nanobind::isinstance<T>(current))
    {
        PyErr_Format(
            PyExc_TypeError,
            "This %U was replaced by another kind, read it again to change it",
            nanobind::type<T>().attr("__name__").ptr()
        );
        nanobind::raise_python_error();
    }

    T& value = live;
    value = nanobind::cast<const T&>(current);
    try
    {
        change(value);
        live.write(self);
    }
    catch (...)
    {
        value = nanobind::cast<const T&>(current);
        throw;
    }
}

template <typename T, typename... Arguments>
auto MakeEdit(void (T::*method)(Arguments...))
{
    return [method](nanobind::handle_t<T> self, Arguments... arguments) {
        Edit<T>(self, [&](T& value) { (value.*method)(arguments...); });
    };
}

template <typename T>
int SetLiveAttribute(PyObject* self, PyObject* name, PyObject* content)
{
    try
    {
        Edit<T>(self, [&](T&) {
            if (PyObject_GenericSetAttr(self, name, content) != 0)
                nanobind::raise_python_error();
        });
        return 0;
    }
    catch (nanobind::python_error& error)
    {
        error.restore();
        return -1;
    }
}

template <typename T>
int TraverseLive(PyObject* self, visitproc visit, void* arg)
{
    Py_VISIT(Py_TYPE(self));
    if (!nanobind::inst_ready(self))
        return 0;

    const auto& live = *nanobind::inst_ptr<Live<T>>(self);
    Py_VISIT(live.read.ptr());
    Py_VISIT(live.write.ptr());
    return 0;
}

template <typename T>
int ClearLive(PyObject* self)
{
    auto& live = *nanobind::inst_ptr<Live<T>>(self);
    live.read.reset();
    live.write.reset();
    return 0;
}

template <typename T>
void BindLive(nanobind::module_& module)
{
    static PyType_Slot slots[] = {
        {Py_tp_setattro, reinterpret_cast<void*>(SetLiveAttribute<T>)},
        {Py_tp_traverse, reinterpret_cast<void*>(TraverseLive<T>)},
        {Py_tp_clear, reinterpret_cast<void*>(ClearLive<T>)},
        {0, nullptr},
    };
    const std::string base_name = nanobind::cast<std::string>(nanobind::type<T>().attr("__name__"));
    const std::string name = "_Live" + base_name;
    nanobind::class_<Live<T>, T>(module, name.c_str(), nanobind::type_slots(slots))
        .def("__copy__", [](const Live<T>& live) { return T(live); });
}

inline void NameProperties(nanobind::module_& module)
{
    for (const nanobind::handle type : module.attr("__dict__").attr("values")())
    {
        if (!nanobind::isinstance<nanobind::type_object>(type))
            continue;
        for (const nanobind::handle entry : type.attr("__dict__").attr("items")())
        {
            const nanobind::object property = entry[1];
            const bool has_name = Py_IS_TYPE(property.ptr(), &PyProperty_Type) &&
                                  nanobind::hasattr(property, "__name__");
            if (has_name)
                property.attr("__name__") = entry[0];
        }
    }
}

template <typename T>
nanobind::object DescribeProperties(nanobind::handle_t<T> self)
{
    nanobind::list fields;
    for (const nanobind::handle name : nanobind::type<T>().attr("__dict__"))
    {
        const nanobind::object property = nanobind::type<T>().attr("__dict__")[name];
        if (Py_IS_TYPE(property.ptr(), &PyProperty_Type))
            fields.append(nanobind::str("{}={!r}").format(name, nanobind::getattr(self, name)));
    }
    return nanobind::str("{}({})").format(
        nanobind::type<T>().attr("__name__"), nanobind::str(", ").attr("join")(fields)
    );
}

}  // namespace chrono_compute::python

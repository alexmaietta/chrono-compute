# SPDX-License-Identifier: BSD-3-Clause
import inspect
from copy import deepcopy
from typing import Any, dataclass_transform

import numpy as np
from numpy.typing import NDArray

from ._chrono_compute import (
    DataType,
    ElementKind,
    StructMember,
    Texture1D,
    Texture2D,
    Texture3D,
    TextureCube,
    define_struct,
)
from ._chrono_compute._values import ValueType

AnyTexture = Texture1D | Texture2D | Texture3D | TextureCube

_classes: dict[DataType, type] = {}


@dataclass_transform(kw_only_default=True)
def struct[T](cls: type[T]) -> type[T]:
    annotations = inspect.get_annotations(cls, eval_str=True)
    members = [StructMember(name, DataType(annotation)) for name, annotation in annotations.items()]
    dtype = define_struct(cls.__name__, members)

    defaults = {name: vars(cls)[name] for name in annotations if name in vars(cls)}
    for name, annotation in annotations.items():
        is_value_type = isinstance(annotation, type) and issubclass(annotation, ValueType)
        if is_value_type:
            defaults[name] = _install_field(cls, name, annotation)

    methods = {
        "__init__": _initialize,
        "__eq__": _equal,
        "__hash__": None,
        "__repr__": _describe,
    }
    for name, value in {"dtype": dtype, "_defaults": defaults, **methods}.items():
        setattr(cls, name, value)
    _classes[dtype] = cls
    return cls


def _install_field(cls: type, name: str, annotation: type) -> Any:
    field = annotation(vars(cls)[name]) if name in vars(cls) else annotation()
    setattr(cls, name, field)
    field.__set_name__(cls, name)
    return field


def pack(values: Any) -> Any:
    if isinstance(values, list):
        return [pack(value) for value in values]
    if isinstance(values, AnyTexture):
        return values.view
    if isinstance(values, ValueType):
        return np.asarray(values)
    if isinstance(getattr(values, "dtype", None), DataType):
        return tuple(pack(getattr(values, member.name)) for member in values.dtype.fields)
    return values


def list_textures(value: Any) -> list[AnyTexture]:
    if isinstance(value, AnyTexture):
        return [value]
    if not isinstance(getattr(value, "dtype", None), DataType) or isinstance(value, ValueType):
        return []
    members = [getattr(value, member.name) for member in value.dtype.fields]
    return [texture for member in members for texture in list_textures(member)]


def unpack(records: NDArray[Any], dtype: DataType) -> list[Any]:
    return [_build(dtype, record) for record in records]


def find_class(dtype: DataType) -> type:
    if dtype not in _classes:
        _classes[dtype] = _make_class(dtype)
    return _classes[dtype]


def _make_class(dtype: DataType) -> type:
    if not dtype.fields:
        return type(dtype.name, (), {"dtype": dtype})

    annotations = {member.name: member.dtype for member in dtype.fields}
    return struct(type(dtype.name, (), {"__annotations__": annotations}))


def _build(dtype: DataType, record: np.void) -> Any:
    instance: Any = object.__new__(find_class(dtype))
    for member in dtype.fields:
        field_dtype = DataType(member.dtype)
        value = record[member.name]
        is_nested = field_dtype.kind == ElementKind.STRUCT
        setattr(instance, member.name, _build(field_dtype, value) if is_nested else value.tolist())
    return instance


def _zero(dtype: DataType) -> Any:
    if dtype.kind == ElementKind.STRUCT:
        return find_class(dtype)()
    return np.zeros(dtype.shape, dtype=dtype.scalar_type.name.lower()).tolist()


def _initialize(self: Any, **values: Any) -> None:
    unknown = values.keys() - {member.name for member in self.dtype.fields}
    if unknown:
        raise TypeError(f"{type(self).__name__} has no fields {sorted(unknown)}")

    for member in self.dtype.fields:
        if member.name in values:
            value = values[member.name]
        elif member.name in self._defaults:
            value = deepcopy(self._defaults[member.name])
        else:
            value = _zero(DataType(member.dtype))
        setattr(self, member.name, value)


def _equal(self: Any, other: Any) -> Any:
    if type(other) is not type(self):
        return NotImplemented
    return all(
        getattr(self, member.name) == getattr(other, member.name) for member in self.dtype.fields
    )


def _describe(self: Any) -> str:
    values = ", ".join(
        f"{member.name}={getattr(self, member.name)!r}" for member in self.dtype.fields
    )
    return f"{type(self).__name__}({values})"

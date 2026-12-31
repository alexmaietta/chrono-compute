// SPDX-License-Identifier: BSD-3-Clause

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <optional>
#include <utility>
#include <variant>
#include <vector>

#include <nanobind/nanobind.h>
#include <nanobind/stl/optional.h>
#include <nanobind/stl/string.h>
#include <nanobind/stl/variant.h>
#include <nanobind/stl/vector.h>

#include "array/dlpack.h"
#include "array/host_values.h"
#include "bindings.h"
#include "chrono_compute/runtime/array/AnyArray.h"
#include "chrono_compute/runtime/array/Array.h"
#include "chrono_compute/runtime/array/IndexedArray.h"
#include "chrono_compute/runtime/core/Error.h"
#include "chrono_compute/runtime/types/DataType.h"

namespace nb = nanobind;
using namespace nb::literals;

namespace chrono_compute::python {

namespace {

using ShapeArgument = std::variant<int32_t, std::vector<int32_t>>;

std::vector<int32_t> ToShape(const ShapeArgument& shape)
{
    if (const int32_t* length = std::get_if<int32_t>(&shape))
        return {*length};
    return std::get<std::vector<int32_t>>(shape);
}

std::optional<int32_t> ReadSliceBound(nb::handle bound)
{
    if (bound.is_none())
        return std::nullopt;
    return nb::cast<int32_t>(bound);
}

ArrayIndex ToArrayIndex(nb::handle key)
{
    if (!nb::isinstance<nb::slice>(key))
        return nb::cast<int32_t>(key);

    const nb::handle step = key.attr("step");
    return ArraySlice{
        ReadSliceBound(key.attr("start")),
        ReadSliceBound(key.attr("stop")),
        step.is_none() ? 1 : nb::cast<int32_t>(step)
    };
}

std::vector<nb::handle> ListKeyItems(nb::handle key)
{
    if (!nb::isinstance<nb::tuple>(key))
        return {key};

    std::vector<nb::handle> items;
    for (nb::handle item : key)
        items.push_back(item);
    return items;
}

bool HoldsIndexArray(nb::handle key)
{
    const std::vector<nb::handle> items = ListKeyItems(key);
    return std::any_of(items.begin(), items.end(), [](nb::handle item) {
        return nb::isinstance<AnyArray>(item);
    });
}

std::optional<AnyArray> ToIndexArray(nb::handle item)
{
    if (nb::isinstance<AnyArray>(item))
        return nb::cast<AnyArray>(item);

    const bool is_full_slice = nb::isinstance<nb::slice>(item) && item.attr("start").is_none() &&
                               item.attr("stop").is_none() && item.attr("step").is_none();
    if (!is_full_slice)
        throw ArgumentError("Index arrays combine only with full slices");
    return std::nullopt;
}

IndexedArray IndexArray(const AnyArray& array, nb::handle key)
{
    std::vector<std::optional<AnyArray>> indices;
    for (nb::handle item : ListKeyItems(key))
        indices.push_back(ToIndexArray(item));
    return IndexedArray(array, indices, array.GetDevice().GetStream());
}

std::vector<ArrayIndex> ToArrayIndices(nb::handle key)
{
    if (!nb::isinstance<nb::tuple>(key))
        return {ToArrayIndex(key)};

    std::vector<ArrayIndex> indices;
    for (nb::handle item : key)
        indices.push_back(ToArrayIndex(item));
    return indices;
}

AnyArray AttachGrad(const AnyArray& array, bool requires_grad, const Stream& stream)
{
    return requires_grad ? array.WithGrad(stream) : array;
}

AnyArray AttachCount(const AnyArray& array, bool appendable, const Stream& stream)
{
    return appendable ? array.WithCount(stream) : array;
}

void BindArray(nb::module_& module)
{
    nb::class_<AnyArray>(module, "array")
        .def(
            "__init__",
            [](AnyArray* array,
               Buffer buffer,
               const DtypeArgument& dtype,
               std::vector<int32_t> shape,
               std::optional<std::vector<int32_t>> strides,
               size_t offset) {
                new (array) AnyArray(
                    std::move(buffer),
                    dtype,
                    std::move(shape),
                    strides.value_or(std::vector<int32_t>{}),
                    offset
                );
            },
            "buffer"_a,
            "dtype"_a,
            "shape"_a,
            "strides"_a = nb::none(),
            "offset"_a = 0
        )
        .def(
            "__init__",
            [](AnyArray* array,
               nb::handle data,
               const std::optional<DtypeArgument>& dtype,
               const std::optional<DeviceArgument>& device,
               const std::optional<Stream>& stream,
               bool requires_grad) {
                const Stream chosen = ChooseStream(stream, ChooseDevice(device, stream));
                new (array)
                    AnyArray(AttachGrad(CreateArray(data, dtype, chosen), requires_grad, chosen));
            },
            "data"_a,
            "dtype"_a = nb::none(),
            "device"_a = nb::none(),
            "stream"_a = nb::none(),
            "requires_grad"_a = false
        )
        .def_prop_ro("device", [](const AnyArray& array) { return array.GetDevice(); })
        .def_prop_ro(
            "dtype", [](const AnyArray& array) { return FindDtypeClass(array.GetDtype()); }
        )
        .def_prop_ro("shape", [](const AnyArray& array) { return ToTuple(array.GetShape()); })
        .def_prop_ro("strides", [](const AnyArray& array) { return ToTuple(array.GetStrides()); })
        .def_prop_ro("size", &AnyArray::GetSize)
        .def_prop_ro("ptr", &AnyArray::GetPtr)
        .def_prop_ro("buffer", [](const AnyArray& array) { return array.GetBuffer(); })
        .def_prop_ro("offset", &AnyArray::GetOffset)
        .def_prop_ro("is_contiguous", &AnyArray::IsContiguous)
        .def_prop_ro("ndim", [](const AnyArray& array) { return array.GetShape().size(); })
        .def_prop_ro("requires_grad", &AnyArray::RequiresGrad)
        .def_prop_ro("grad", &AnyArray::GetGrad)
        .def(
            "with_grad",
            [](const AnyArray& array,
               const std::optional<AnyArray>& grad,
               const std::optional<Stream>& stream) {
                return grad ? array.WithGrad(*grad)
                            : array.WithGrad(ChooseStream(stream, array.GetDevice()));
            },
            "grad"_a = nb::none(),
            "stream"_a = nb::none()
        )
        .def("with_retained_grad", &AnyArray::WithRetainedGrad)
        .def_prop_ro("retains_grad", &AnyArray::RetainsGrad)
        .def("detach", &AnyArray::Detach)
        .def_prop_ro("appendable", &AnyArray::IsAppendable)
        .def_prop_ro("count", &AnyArray::GetCount)
        .def(
            "with_count",
            [](const AnyArray& array, const std::optional<Stream>& stream) {
                return array.WithCount(ChooseStream(stream, array.GetDevice()));
            },
            "stream"_a = nb::none()
        )
        .def("__len__", [](const AnyArray& array) { return array.GetShape()[0]; })
        .def(
            "__str__",
            [](const AnyArray& array) {
                return nb::str(ToNumpy(array, ChooseStream(std::nullopt, array.GetDevice())));
            }
        )
        .def(
            "__repr__",
            [](const AnyArray& array) {
                return nb::str("array(shape={}, dtype={}, device={})")
                    .format(
                        ToTuple(array.GetShape()),
                        array.GetDtype().GetName(),
                        array.GetDevice().GetAlias()
                    );
            }
        )
        .def(
            "__array__",
            [](const AnyArray&, nb::handle, nb::handle) -> nb::object {
                throw nb::type_error(
                    "Arrays don't convert to NumPy implicitly, call array.numpy() instead"
                );
            },
            "dtype"_a = nb::none(),
            "copy"_a = nb::none()
        )
        .def(
            "__dlpack_device__",
            &DescribeDlpackDevice,
            nb::sig("def __dlpack_device__(self) -> tuple[int, int]")
        )
        .def(
            "__dlpack__",
            &ExportDlpack,
            nb::sig(
                "def __dlpack__(self, *, stream: int | None = None, "
                "max_version: tuple[int, int] | None = None, "
                "dl_device: tuple[int, int] | None = None, "
                "copy: bool | None = None) -> typing_extensions.CapsuleType"
            )
        )
        .def_prop_ro("__cuda_array_interface__", &DescribeCudaArray)
        .def(
            "__getitem__",
            [](const AnyArray& array, nb::handle key) -> nb::object {
                if (HoldsIndexArray(key))
                    return nb::cast(IndexArray(array, key));
                return nb::cast(array[ToArrayIndices(key)]);
            },
            "key"_a,
            nb::sig(
                "@overload\n"
                "def __getitem__(self, key: int | slice | tuple[int | slice, ...]) -> array: ...\n"
                "@typing.overload\n"
                "def __getitem__(self, key: array) -> indexedarray: ...\n"
                "@typing.overload\n"
                "def __getitem__(self, key: tuple[int | slice | array, ...]) -> array | "
                "indexedarray"
            )
        )
        .def("transpose", &AnyArray::Transpose, "axes"_a = nb::none())
        .def(
            "reshape",
            [](const AnyArray& array, const ShapeArgument& shape) {
                return array.Reshape(ToShape(shape));
            },
            "shape"_a
        )
        .def("flatten", &AnyArray::Flatten)
        .def(
            "view",
            [](const AnyArray& array, const DtypeArgument& dtype) { return array.View(dtype); },
            "dtype"_a
        )
        .def(
            "to",
            [](const AnyArray& array,
               const DeviceArgument& device,
               const std::optional<Stream>& stream) {
                return array.To(ChooseStream(stream, device));
            },
            "device"_a,
            "stream"_a = nb::none()
        )
        .def(
            "contiguous",
            [](const AnyArray& array, const std::optional<Stream>& stream) {
                return array.Contiguous(ChooseStream(stream, array.GetDevice()));
            },
            "stream"_a = nb::none()
        )
        .def(
            "zero",
            [](const AnyArray& array, const std::optional<Stream>& stream) {
                array.Zero(ChooseStream(stream, array.GetDevice()));
            },
            "stream"_a = nb::none()
        )
        .def(
            "fill",
            [](const AnyArray& array, nb::handle value, const std::optional<Stream>& stream) {
                array.Fill(
                    ReadableData(ToNumpyElement(value, array.GetDtype())),
                    ChooseStream(stream, array.GetDevice())
                );
            },
            "value"_a,
            "stream"_a = nb::none()
        )
        .def(
            "assign",
            [](const AnyArray& array, nb::handle data, const std::optional<Stream>& stream) {
                Assign(array, data, ChooseStream(stream, array.GetDevice()));
            },
            "data"_a,
            "stream"_a = nb::none()
        )
        .def(
            "numpy",
            [](const AnyArray& array, const std::optional<Stream>& stream) {
                return ToNumpy(array, ChooseStream(stream, array.GetDevice()));
            },
            "stream"_a = nb::none(),
            nb::sig(
                "def numpy(self, stream: Stream | None = None) -> "
                "numpy.typing.NDArray[typing.Any]"
            )
        )
        .def(
            "read_async",
            [](const AnyArray& array, const std::optional<Stream>& stream) {
                return array.ReadAsync(ChooseStream(stream, array.GetDevice()));
            },
            "stream"_a = nb::none()
        )
        .def(
            "list",
            [](const AnyArray& array, const std::optional<Stream>& stream) {
                return List(array, ChooseStream(stream, array.GetDevice()));
            },
            "stream"_a = nb::none(),
            nb::sig("def list(self, stream: Stream | None = None) -> list[typing.Any]")
        )
        .def(
            "read_item",
            [](const AnyArray& array, size_t index, const std::optional<Stream>& stream) {
                return ReadItem(array, index, ChooseStream(stream, array.GetDevice()));
            },
            "index"_a = 0,
            "stream"_a = nb::none(),
            nb::sig(
                "def read_item(self, index: int = 0, stream: Stream | None = None) -> typing.Any"
            )
        );
}

void BindArrayReadback(nb::module_& module)
{
    nb::class_<ArrayReadback>(module, "ArrayReadback")
        .def_prop_ro("dtype", &ArrayReadback::GetDtype)
        .def_prop_ro(
            "shape", [](const ArrayReadback& readback) { return ToTuple(readback.GetShape()); }
        )
        .def_prop_ro("size", &ArrayReadback::GetSize)
        .def_prop_ro("is_complete", &ArrayReadback::IsComplete)
        .def("synchronize", &ArrayReadback::Synchronize, nb::call_guard<nb::gil_scoped_release>())
        .def(
            "numpy",
            [](const ArrayReadback& readback) { return ToNumpy(readback); },
            nb::sig("def numpy(self) -> numpy.typing.NDArray[typing.Any]")
        )
        .def(
            "list",
            [](const ArrayReadback& readback) { return List(readback); },
            nb::sig("def list(self) -> list[typing.Any]")
        );
}

void BindCreation(nb::module_& module)
{
    module.def(
        "empty",
        [](const ShapeArgument& shape,
           const DtypeArgument& dtype,
           const std::optional<DeviceArgument>& device,
           bool requires_grad,
           bool appendable) {
            const Device chosen = ChooseDevice(device);
            const Stream stream = chosen.GetStream();
            const AnyArray array =
                AttachCount(Empty(ToShape(shape), dtype, chosen), appendable, stream);
            return AttachGrad(array, requires_grad, stream);
        },
        "shape"_a,
        "dtype"_a = dtype_for<float>,
        "device"_a = nb::none(),
        "requires_grad"_a = false,
        "appendable"_a = false
    );
    module.def(
        "zeros",
        [](const ShapeArgument& shape,
           const DtypeArgument& dtype,
           const std::optional<DeviceArgument>& device,
           const std::optional<Stream>& stream,
           bool requires_grad,
           bool appendable) {
            const Stream chosen = ChooseStream(stream, ChooseDevice(device, stream));
            const AnyArray array =
                AttachCount(Zeros(ToShape(shape), dtype, chosen), appendable, chosen);
            return AttachGrad(array, requires_grad, chosen);
        },
        "shape"_a,
        "dtype"_a = dtype_for<float>,
        "device"_a = nb::none(),
        "stream"_a = nb::none(),
        "requires_grad"_a = false,
        "appendable"_a = false
    );
    module.def(
        "ones",
        [](const ShapeArgument& shape,
           const DtypeArgument& dtype,
           const std::optional<DeviceArgument>& device,
           const std::optional<Stream>& stream,
           bool requires_grad) {
            const Stream chosen = ChooseStream(stream, ChooseDevice(device, stream));
            return AttachGrad(Ones(ToShape(shape), dtype, chosen), requires_grad, chosen);
        },
        "shape"_a,
        "dtype"_a = dtype_for<float>,
        "device"_a = nb::none(),
        "stream"_a = nb::none(),
        "requires_grad"_a = false
    );
    module.def(
        "full",
        [](const ShapeArgument& shape,
           nb::handle value,
           const DtypeArgument& dtype,
           const std::optional<DeviceArgument>& device,
           const std::optional<Stream>& stream,
           bool requires_grad) {
            const Stream chosen = ChooseStream(stream, ChooseDevice(device, stream));
            const AnyArray filled =
                Full(ToShape(shape), dtype, ReadableData(ToNumpyElement(value, dtype)), chosen);
            return AttachGrad(filled, requires_grad, chosen);
        },
        "shape"_a,
        "value"_a,
        "dtype"_a = dtype_for<float>,
        "device"_a = nb::none(),
        "stream"_a = nb::none(),
        "requires_grad"_a = false
    );

    module.def(
        "from_dlpack",
        &ImportDlpack,
        "source"_a,
        "dtype"_a = nb::none(),
        "device"_a = nb::none(),
        "stream"_a = nb::none(),
        "copy"_a = nb::none()
    );
    module.def("empty_like", [](const AnyArray& src) { return EmptyLike(src); }, "src"_a);
    module.def(
        "zeros_like",
        [](const AnyArray& src, const std::optional<Stream>& stream) {
            return ZerosLike(src, ChooseStream(stream, src.GetDevice()));
        },
        "src"_a,
        "stream"_a = nb::none()
    );
    module.def(
        "ones_like",
        [](const AnyArray& src, const std::optional<Stream>& stream) {
            return OnesLike(src, ChooseStream(stream, src.GetDevice()));
        },
        "src"_a,
        "stream"_a = nb::none()
    );
    module.def(
        "full_like",
        [](const AnyArray& src, nb::handle value, const std::optional<Stream>& stream) {
            return FullLike(
                src,
                ReadableData(ToNumpyElement(value, src.GetDtype())),
                ChooseStream(stream, src.GetDevice())
            );
        },
        "src"_a,
        "value"_a,
        "stream"_a = nb::none()
    );
}

void BindCopies(nb::module_& module)
{
    module.def(
        "copy",
        [](const AnyArray& dest,
           const AnyArray& src,
           size_t dest_offset,
           size_t src_offset,
           const std::optional<size_t>& count,
           const std::optional<Stream>& stream) {
            Copy(dest, src, ChooseStream(stream, dest.GetDevice()), dest_offset, src_offset, count);
        },
        "dest"_a,
        "src"_a,
        "dest_offset"_a = 0,
        "src_offset"_a = 0,
        "count"_a = nb::none(),
        "stream"_a = nb::none()
    );
    module.def(
        "copy",
        [](const AnyArray& dest,
           nb::handle src,
           size_t dest_offset,
           size_t src_offset,
           const std::optional<size_t>& count,
           const std::optional<Stream>& stream) {
            CopyFromHost(
                dest, src, {dest_offset, src_offset, count}, ChooseStream(stream, dest.GetDevice())
            );
        },
        "dest"_a,
        "src"_a,
        "dest_offset"_a = 0,
        "src_offset"_a = 0,
        "count"_a = nb::none(),
        "stream"_a = nb::none()
    );
    module.def(
        "copy",
        [](nb::handle dest,
           const AnyArray& src,
           size_t dest_offset,
           size_t src_offset,
           const std::optional<size_t>& count,
           const std::optional<Stream>& stream) {
            CopyToHost(
                dest, src, {dest_offset, src_offset, count}, ChooseStream(stream, src.GetDevice())
            );
        },
        "dest"_a,
        "src"_a,
        "dest_offset"_a = 0,
        "src_offset"_a = 0,
        "count"_a = nb::none(),
        "stream"_a = nb::none()
    );
    module.def(
        "clone",
        [](const AnyArray& src,
           const std::optional<DeviceArgument>& device,
           const std::optional<Stream>& stream) {
            const Device fallback = stream ? stream->GetDevice() : src.GetDevice();
            return Clone(src, ChooseStream(stream, device ? *device : fallback));
        },
        "src"_a,
        "device"_a = nb::none(),
        "stream"_a = nb::none()
    );
}

}  // namespace

void BindArrays(nb::module_& module)
{
    BindArrayReadback(module);
    BindArray(module);
    BindCreation(module);
    BindCopies(module);
}

}  // namespace chrono_compute::python

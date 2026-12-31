// SPDX-License-Identifier: BSD-3-Clause

#include <optional>
#include <variant>
#include <vector>

#include <nanobind/nanobind.h>
#include <nanobind/stl/optional.h>
#include <nanobind/stl/variant.h>
#include <nanobind/stl/vector.h>

#include "array/host_values.h"
#include "bindings.h"
#include "chrono_compute/runtime/array/IndexedArray.h"

namespace nb = nanobind;
using namespace nb::literals;

namespace chrono_compute::python {

namespace {

using IndicesArgument = std::optional<std::variant<AnyArray, std::vector<std::optional<AnyArray>>>>;

std::vector<std::optional<AnyArray>> ToIndices(const IndicesArgument& indices)
{
    if (!indices)
        return {};
    if (const AnyArray* first_axis = std::get_if<AnyArray>(&*indices))
        return {*first_axis};
    return std::get<std::vector<std::optional<AnyArray>>>(*indices);
}

AnyArray ToDeviceValues(const IndexedArray& array, nb::handle data, const Stream& stream)
{
    if (nb::isinstance<AnyArray>(data))
        return nb::cast<AnyArray>(data);
    return CreateArray(data, array.GetDtype(), stream);
}

}  // namespace

void BindIndexedArrays(nb::module_& module)
{
    nb::class_<IndexedArray>(module, "indexedarray")
        .def(
            "__init__",
            [](IndexedArray* array,
               const AnyArray& data,
               const IndicesArgument& indices,
               const std::optional<Stream>& stream) {
                new (array)
                    IndexedArray(data, ToIndices(indices), ChooseStream(stream, data.GetDevice()));
            },
            "data"_a,
            "indices"_a = nb::none(),
            "stream"_a = nb::none()
        )
        .def_prop_ro("data", &IndexedArray::GetData)
        .def_prop_ro("indices", &IndexedArray::GetIndices)
        .def_prop_ro("lookups", &IndexedArray::GetLookups)
        .def_prop_ro("device", &IndexedArray::GetDevice)
        .def_prop_ro(
            "dtype", [](const IndexedArray& array) { return FindDtypeClass(array.GetDtype()); }
        )
        .def_prop_ro("shape", [](const IndexedArray& array) { return ToTuple(array.GetShape()); })
        .def_prop_ro("size", &IndexedArray::GetSize)
        .def_prop_ro("ndim", [](const IndexedArray& array) { return array.GetShape().size(); })
        .def("__len__", [](const IndexedArray& array) { return array.GetShape()[0]; })
        .def(
            "__str__",
            [](const IndexedArray& array) {
                const Stream stream = array.GetDevice().GetStream();
                return nb::str(ToNumpy(array.Detach().Contiguous(stream), stream));
            }
        )
        .def(
            "__repr__",
            [](const IndexedArray& array) {
                return nb::str("indexedarray(shape={}, dtype={}, device={})")
                    .format(
                        ToTuple(array.GetShape()),
                        array.GetDtype().GetName(),
                        array.GetDevice().GetAlias()
                    );
            }
        )
        .def("detach", &IndexedArray::Detach)
        .def(
            "contiguous",
            [](const IndexedArray& array, const std::optional<Stream>& stream) {
                return array.Contiguous(ChooseStream(stream, array.GetDevice()));
            },
            "stream"_a = nb::none()
        )
        .def(
            "zero",
            [](const IndexedArray& array, const std::optional<Stream>& stream) {
                array.Zero(ChooseStream(stream, array.GetDevice()));
            },
            "stream"_a = nb::none()
        )
        .def(
            "fill",
            [](const IndexedArray& array, nb::handle value, const std::optional<Stream>& stream) {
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
            [](const IndexedArray& array, nb::handle data, const std::optional<Stream>& stream) {
                const Stream chosen = ChooseStream(stream, array.GetDevice());
                array.Assign(ToDeviceValues(array, data, chosen), chosen);
            },
            "data"_a,
            "stream"_a = nb::none()
        )
        .def(
            "numpy",
            [](const IndexedArray& array, const std::optional<Stream>& stream) {
                const Stream chosen = ChooseStream(stream, array.GetDevice());
                return ToNumpy(array.Detach().Contiguous(chosen), chosen);
            },
            "stream"_a = nb::none(),
            nb::sig(
                "def numpy(self, stream: Stream | None = None) -> "
                "numpy.typing.NDArray[typing.Any]"
            )
        )
        .def(
            "read_async",
            [](const IndexedArray& array, const std::optional<Stream>& stream) {
                const Stream chosen = ChooseStream(stream, array.GetDevice());
                return array.Detach().Contiguous(chosen).ReadAsync(chosen);
            },
            "stream"_a = nb::none()
        )
        .def(
            "list",
            [](const IndexedArray& array, const std::optional<Stream>& stream) {
                const Stream chosen = ChooseStream(stream, array.GetDevice());
                return List(array.Detach().Contiguous(chosen), chosen);
            },
            "stream"_a = nb::none(),
            nb::sig("def list(self, stream: Stream | None = None) -> list[typing.Any]")
        );
}

}  // namespace chrono_compute::python

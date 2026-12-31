// SPDX-License-Identifier: BSD-3-Clause

#include "array/host_values.h"

#include <algorithm>
#include <optional>
#include <string>
#include <vector>

#include <nanobind/ndarray.h>
#include <nanobind/stl/string.h>
#include <nanobind/stl/vector.h>

#include "bindings.h"
#include "chrono_compute/runtime/core/Error.h"

namespace nb = nanobind;
using namespace nb::literals;

namespace chrono_compute::python {

namespace {

struct NumpyScalar {
    ScalarType type;
    const char* name;
};

constexpr NumpyScalar numpy_scalars[] = {
    {ScalarType::Bool, "bool"},
    {ScalarType::Int8, "int8"},
    {ScalarType::UInt8, "uint8"},
    {ScalarType::Int16, "int16"},
    {ScalarType::UInt16, "uint16"},
    {ScalarType::Int32, "int32"},
    {ScalarType::UInt32, "uint32"},
    {ScalarType::Int64, "int64"},
    {ScalarType::UInt64, "uint64"},
    {ScalarType::Float16, "float16"},
    {ScalarType::Float32, "float32"},
    {ScalarType::Float64, "float64"},
};

const char* NameNumpyScalar(ScalarType type)
{
    for (const NumpyScalar& scalar : numpy_scalars)
    {
        if (scalar.type == type)
            return scalar.name;
    }
    throw ArgumentError("{} has no NumPy counterpart", DataType{type}.GetName());
}

ScalarType FindScalarType(nb::handle numpy_dtype)
{
    const std::string name = nb::cast<std::string>(numpy_dtype.attr("name"));
    for (const NumpyScalar& scalar : numpy_scalars)
    {
        if (name == scalar.name)
            return scalar.type;
    }
    throw ArgumentError("No array dtype matches the NumPy dtype {}", name);
}

nb::module_ ImportNumpy()
{
    return nb::module_::import_("numpy");
}

nb::object PackRecords(nb::handle data, const DataType& dtype)
{
    if (dtype.kind != ElementKind::Struct)
        return nb::borrow(data);
    return nb::module_::import_("chrono_compute._structs").attr("pack")(data);
}

bool HoldsBFloat16(const DataType& dtype)
{
    return dtype.kind != ElementKind::Struct && dtype.scalar_type == ScalarType::BFloat16;
}

nb::object EncodeBFloat16(nb::handle data)
{
    const nb::module_ numpy = ImportNumpy();
    const nb::object values = numpy.attr("asarray")(data, "dtype"_a = "float32", "order"_a = "C");
    const nb::object stored = numpy.attr("empty")(values.attr("shape"), "dtype"_a = "uint16");

    const auto source = nb::cast<nb::ndarray<const float, nb::c_contig, nb::device::cpu>>(values);
    const auto target = nb::cast<nb::ndarray<uint16_t, nb::c_contig, nb::device::cpu>>(stored);
    std::transform(source.data(), source.data() + source.size(), target.data(), [](float value) {
        return BFloat16(value).bits;
    });
    return stored;
}

nb::object EncodeArray(nb::handle data, const DataType& dtype)
{
    return ImportNumpy().attr("atleast_1d")(EncodeElements(data, dtype));
}

std::vector<int32_t> DescribeArrayShape(nb::handle values, const DataType& dtype)
{
    return RemoveElementAxes(nb::cast<std::vector<int32_t>>(values.attr("shape")), dtype);
}

nb::object ViewBytes(nb::handle values)
{
    if (!nb::cast<bool>(values.attr("flags").attr("c_contiguous")))
        throw ArgumentError(
            "Copying between the host and a device needs a C-contiguous NumPy array"
        );
    return values.attr("reshape")(-1).attr("view")("uint8");
}

std::byte* WritableData(nb::handle values, nb::handle numpy_dtype)
{
    const bool is_writable = values.attr("dtype").equal(numpy_dtype) &&
                             nb::cast<bool>(values.attr("flags").attr("writeable"));
    if (!is_writable)
        throw ArgumentError(
            "Copying to the host needs a writable NumPy array of {}",
            nb::cast<std::string>(nb::str(numpy_dtype))
        );

    const auto bytes = nb::cast<nb::ndarray<nb::c_contig, nb::device::cpu>>(ViewBytes(values));
    return static_cast<std::byte*>(bytes.data());
}

size_t CountHostElements(nb::handle values, const DataType& dtype)
{
    return nb::cast<size_t>(values.attr("nbytes")) / dtype.GetSize();
}

std::optional<DataType> FindElementDtype(nb::handle data)
{
    if (const std::optional<DataType> dtype = FindDtypeAttribute(data))
        return dtype;

    const bool is_sequence = nb::isinstance<nb::list>(data) || nb::isinstance<nb::tuple>(data);
    if (!is_sequence || nb::len(data) == 0)
        return std::nullopt;
    return FindElementDtype(data[0]);
}

template <typename Read>
nb::object FillElements(const DataType& dtype, std::vector<int32_t> shape, const Read& read)
{
    const std::vector<int32_t> element_shape = dtype.GetShape();
    shape.insert(shape.end(), element_shape.begin(), element_shape.end());

    const nb::object stored_dtype = DescribeStoredDtype(dtype);
    nb::object values = ImportNumpy().attr("empty")(nb::cast(shape), "dtype"_a = stored_dtype);
    std::byte* data = WritableData(values, stored_dtype);
    {
        const nb::gil_scoped_release unlocked;
        read(data);
    }
    return values;
}

nb::object ListElements(nb::handle elements, const DataType& dtype)
{
    std::vector<int32_t> shape = dtype.GetShape();
    shape.insert(shape.begin(), -1);
    const nb::object values = elements.attr("reshape")(nb::tuple(nb::cast(shape)));

    if (dtype.IsNamedStruct())
        return nb::module_::import_("chrono_compute._structs").attr("unpack")(values, dtype);
    if (dtype.kind != ElementKind::Scalar && dtype.kind != ElementKind::Struct)
        return ListValues(values, dtype);
    return DecodeElements(values, dtype).attr("tolist")();
}

}  // namespace

nb::object DescribeNumpyDtype(const DataType& dtype)
{
    const nb::module_ numpy = ImportNumpy();
    if (dtype.kind != ElementKind::Struct)
        return numpy.attr("dtype")(NameNumpyScalar(dtype.scalar_type));

    nb::list names;
    nb::list formats;
    nb::list offsets;
    for (const StructField& field : dtype.fields)
    {
        names.append(field.name);
        formats.append(
            nb::make_tuple(
                DescribeNumpyDtype(field.dtype), nb::tuple(nb::cast(field.dtype.GetShape()))
            )
        );
        offsets.append(field.offset);
    }

    nb::dict layout;
    layout["names"] = names;
    layout["formats"] = formats;
    layout["offsets"] = offsets;
    layout["itemsize"] = dtype.GetSize();
    return numpy.attr("dtype")(layout);
}

nb::object DescribeStoredDtype(const DataType& dtype)
{
    if (HoldsBFloat16(dtype))
        return ImportNumpy().attr("dtype")("uint16");
    return DescribeNumpyDtype(dtype);
}

nb::object EncodeElements(nb::handle data, const DataType& dtype)
{
    if (HoldsBFloat16(dtype))
        return EncodeBFloat16(data);
    return ImportNumpy().attr("asarray")(
        PackRecords(data, dtype), "dtype"_a = DescribeNumpyDtype(dtype), "order"_a = "C"
    );
}

nb::object DecodeElements(nb::handle stored, const DataType& dtype)
{
    if (!HoldsBFloat16(dtype))
        return nb::borrow(stored);

    constexpr int dropped_bits = 16;
    const nb::object float_bits =
        ImportNumpy().attr("left_shift")(stored, dropped_bits, "dtype"_a = "uint32");
    return float_bits.attr("view")("float32");
}

std::vector<int32_t> RemoveElementAxes(std::vector<int32_t> shape, const DataType& dtype)
{
    const std::vector<int32_t> element_shape = dtype.GetShape();
    const bool ends_with_element =
        shape.size() >= element_shape.size() &&
        std::equal(element_shape.begin(), element_shape.end(), shape.end() - element_shape.size());
    if (!ends_with_element)
        throw ArgumentError(
            "Values of this dtype need trailing axes of shape {}",
            nb::str(nb::tuple(nb::cast(element_shape))).c_str()
        );

    shape.resize(shape.size() - element_shape.size());
    return shape;
}

std::optional<DataType> FindDtypeAttribute(nb::handle value)
{
    const bool has_struct_dtype =
        nb::hasattr(value, "dtype") && nb::isinstance<DataType>(value.attr("dtype"));
    if (!has_struct_dtype)
        return std::nullopt;
    return nb::cast<DataType>(value.attr("dtype"));
}

const std::byte* ReadableData(nb::handle values)
{
    const auto bytes =
        nb::cast<nb::ndarray<nb::ro, nb::c_contig, nb::device::cpu>>(ViewBytes(values));
    return static_cast<const std::byte*>(bytes.data());
}

nb::object ToNumpyElement(nb::handle value, const DataType& dtype)
{
    const nb::module_ numpy = ImportNumpy();
    const nb::object element = EncodeElements(value, dtype);
    return numpy.attr("ascontiguousarray")(
        numpy.attr("broadcast_to")(element, nb::tuple(nb::cast(dtype.GetShape())))
    );
}

AnyArray CreateArray(nb::handle data, const std::optional<DataType>& dtype, const Stream& stream)
{
    const std::optional<DataType> given = dtype ? dtype : FindElementDtype(data);
    const nb::object values =
        given ? EncodeArray(data, *given) : ImportNumpy().attr("ascontiguousarray")(data);
    const DataType element = given ? *given : DataType{FindScalarType(values.attr("dtype"))};

    const AnyArray array = Empty(DescribeArrayShape(values, element), element, stream.GetDevice());
    array.Write(0, ReadableData(values), array.GetSize(), stream);
    return array;
}

void Assign(const AnyArray& array, nb::handle data, const Stream& stream)
{
    const nb::object values = EncodeArray(data, array.GetDtype());
    if (DescribeArrayShape(values, array.GetDtype()) != array.GetShape())
        throw ArgumentError("Assigned values must match the shape of the array");
    array.Write(0, ReadableData(values), array.GetSize(), stream);
}

nb::object ReadElements(const AnyArray& array, const Stream& stream)
{
    return FillElements(array.GetDtype(), array.GetShape(), [&](std::byte* data) {
        array.Read(0, data, array.GetSize(), stream);
    });
}

nb::object ReadElements(const ArrayReadback& readback)
{
    return FillElements(readback.GetDtype(), readback.GetShape(), [&](std::byte* data) {
        readback.Read(data);
    });
}

nb::object ToNumpy(const AnyArray& array, const Stream& stream)
{
    return DecodeElements(ReadElements(array, stream), array.GetDtype());
}

nb::object ToNumpy(const ArrayReadback& readback)
{
    return DecodeElements(ReadElements(readback), readback.GetDtype());
}

nb::object List(const AnyArray& array, const Stream& stream)
{
    return ListElements(ReadElements(array, stream), array.GetDtype());
}

nb::object ReadItem(const AnyArray& array, size_t index, const Stream& stream)
{
    RequireElementRange(index, 1, array.GetSize());

    const std::vector<int32_t>& shape = array.GetShape();
    std::vector<ArrayIndex> position(shape.size());
    for (size_t axis = shape.size(); axis-- > 0;)
    {
        const int32_t row = static_cast<int32_t>(index % shape[axis]);
        position[axis] = ArraySlice{row, row + 1};
        index /= shape[axis];
    }
    return List(array[position], stream)[nb::int_(0)];
}

nb::object List(const ArrayReadback& readback)
{
    return ListElements(ReadElements(readback), readback.GetDtype());
}

void CopyFromHost(
    const AnyArray& dest,
    nb::handle src,
    const CopyRange& range,
    const Stream& stream
)
{
    const DataType& dtype = dest.GetDtype();
    const nb::object values = EncodeArray(src, dtype);
    const size_t available = CountHostElements(values, dtype);
    const size_t copied = range.count.value_or(available);
    RequireElementRange(range.src_offset, copied, available);

    dest.Write(
        range.dest_offset, ReadableData(values) + dtype.GetSize() * range.src_offset, copied, stream
    );
}

void CopyToHost(nb::handle dest, const AnyArray& src, const CopyRange& range, const Stream& stream)
{
    const DataType& dtype = src.GetDtype();
    std::byte* data = WritableData(dest, DescribeNumpyDtype(dtype));
    const size_t copied = range.count.value_or(src.GetSize());
    RequireElementRange(range.dest_offset, copied, CountHostElements(dest, dtype));

    const nb::gil_scoped_release unlocked;
    src.Read(range.src_offset, data + dtype.GetSize() * range.dest_offset, copied, stream);
}

}  // namespace chrono_compute::python

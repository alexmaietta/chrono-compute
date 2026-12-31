// SPDX-License-Identifier: BSD-3-Clause

#include "array/dlpack.h"

#include <cstdint>
#include <limits>
#include <memory>
#include <string>
#include <tuple>
#include <utility>
#include <vector>

#include <nanobind/ndarray.h>
#include <nanobind/stl/tuple.h>

#include "array/host_values.h"
#include "bindings.h"
#include "chrono_compute/runtime/core/Error.h"
#include "chrono_compute/runtime/interop/Cpu.h"
#include "chrono_compute/runtime/interop/Cuda.h"

namespace nb = nanobind;
using namespace nb::literals;

namespace chrono_compute::python {

namespace {

struct DlpackScalar {
    ScalarType type;
    nb::dlpack::dtype dtype;
};

constexpr DlpackScalar DescribeDlpackScalar(
    ScalarType type,
    nb::dlpack::dtype_code code,
    uint8_t bits
)
{
    return {type, {static_cast<uint8_t>(code), bits, 1}};
}

constexpr DlpackScalar dlpack_scalars[] = {
    DescribeDlpackScalar(ScalarType::Bool, nb::dlpack::dtype_code::Bool, 8),
    DescribeDlpackScalar(ScalarType::Int8, nb::dlpack::dtype_code::Int, 8),
    DescribeDlpackScalar(ScalarType::UInt8, nb::dlpack::dtype_code::UInt, 8),
    DescribeDlpackScalar(ScalarType::Int16, nb::dlpack::dtype_code::Int, 16),
    DescribeDlpackScalar(ScalarType::UInt16, nb::dlpack::dtype_code::UInt, 16),
    DescribeDlpackScalar(ScalarType::Int32, nb::dlpack::dtype_code::Int, 32),
    DescribeDlpackScalar(ScalarType::UInt32, nb::dlpack::dtype_code::UInt, 32),
    DescribeDlpackScalar(ScalarType::Int64, nb::dlpack::dtype_code::Int, 64),
    DescribeDlpackScalar(ScalarType::UInt64, nb::dlpack::dtype_code::UInt, 64),
    DescribeDlpackScalar(ScalarType::Float16, nb::dlpack::dtype_code::Float, 16),
    DescribeDlpackScalar(ScalarType::BFloat16, nb::dlpack::dtype_code::Bfloat, 16),
    DescribeDlpackScalar(ScalarType::Float32, nb::dlpack::dtype_code::Float, 32),
    DescribeDlpackScalar(ScalarType::Float64, nb::dlpack::dtype_code::Float, 64),
};

nb::dlpack::dtype FindDlpackDtype(const DataType& dtype)
{
    for (const DlpackScalar& scalar : dlpack_scalars)
    {
        const bool is_match = dtype.kind != ElementKind::Struct && scalar.type == dtype.scalar_type;
        if (is_match)
            return scalar.dtype;
    }
    throw ArgumentError("DLPack cannot describe elements of {}", dtype.GetName());
}

struct TensorScalar {
    ScalarType type;
    bool is_complex;

    DataType GetDefaultElement() const
    {
        return is_complex ? DescribeVector(2, type) : DataType{type};
    }
};

nb::dlpack::dtype FindRealDtype(const nb::dlpack::dtype& dtype)
{
    const bool is_complex = dtype.code == static_cast<uint8_t>(nb::dlpack::dtype_code::Complex);
    if (!is_complex)
        return dtype;
    return {
        static_cast<uint8_t>(nb::dlpack::dtype_code::Float),
        static_cast<uint8_t>(dtype.bits / 2),
        dtype.lanes
    };
}

TensorScalar FindTensorScalar(const nb::dlpack::dtype& dtype)
{
    const nb::dlpack::dtype real = FindRealDtype(dtype);
    for (const DlpackScalar& scalar : dlpack_scalars)
    {
        if (scalar.dtype == real)
            return {scalar.type, real != dtype};
    }
    throw ArgumentError(
        "No array dtype matches DLPack type code {} with {} bits",
        static_cast<int>(dtype.code),
        static_cast<int>(dtype.bits)
    );
}

struct DlpackDevice {
    int type;
    int ordinal;
};

DlpackDevice RequireDlpackDevice(const Device& device)
{
    if (device.GetBackendKind() == BackendKind::Cpu)
        return {nb::device::cpu::value, 0};

    const std::optional<BackendKind> driver = cuda::FindDriver(device);
    if (!driver)
        throw UnsupportedError(
            "DLPack needs the 'cpu' device or one CUDA or HIP can use, not {}, call array.numpy() "
            "instead",
            device.GetName()
        );

    const int type =
        *driver == BackendKind::Hip ? nb::device::rocm::value : nb::device::cuda::value;
    return {type, *cuda::FindOrdinal(device)};
}

struct TensorLayout {
    std::vector<size_t> shape;
    std::vector<int64_t> strides;
};

TensorLayout DescribeTensor(const AnyArray& array)
{
    const DataType& dtype = array.GetDtype();
    const int64_t scalar_size = static_cast<int64_t>(DataType{dtype.scalar_type}.GetSize());
    TensorLayout layout;
    for (size_t axis = 0; axis < array.GetShape().size(); ++axis)
    {
        const int64_t stride = array.GetStrides()[axis];
        if (stride % scalar_size != 0)
            throw ArgumentError("DLPack needs strides that are whole numbers of scalars");
        layout.shape.push_back(static_cast<size_t>(array.GetShape()[axis]));
        layout.strides.push_back(stride / scalar_size);
    }

    int64_t remaining = static_cast<int64_t>(dtype.GetSize()) / scalar_size;
    for (const int32_t extent : dtype.GetShape())
    {
        remaining /= extent;
        layout.shape.push_back(static_cast<size_t>(extent));
        layout.strides.push_back(remaining);
    }
    return layout;
}

template <typename T>
nb::object OwnCopy(const T& value)
{
    return nb::capsule(new T(value), [](void* owned) noexcept { delete static_cast<T*>(owned); });
}

using SharedTensor = nb::ndarray<nb::ro>;

int32_t NarrowExtent(int64_t extent)
{
    const bool fits = extent >= 0 && extent <= std::numeric_limits<int32_t>::max();
    if (!fits)
        throw ArgumentError("Arrays cannot hold a DLPack extent or stride of {}", extent);
    return static_cast<int32_t>(extent);
}

struct ByteLayout {
    std::vector<int32_t> shape;
    std::vector<int32_t> strides;
    size_t size;
};

ByteLayout DescribeBytes(const SharedTensor& tensor)
{
    const int64_t scalar_size = static_cast<int64_t>(tensor.itemsize());
    ByteLayout layout = {{}, {}, tensor.size() == 0 ? 0 : tensor.itemsize()};
    for (size_t axis = 0; axis < tensor.ndim(); ++axis)
    {
        const int32_t extent = NarrowExtent(static_cast<int64_t>(tensor.shape(axis)));
        const int32_t stride = extent > 1 ? NarrowExtent(tensor.stride(axis) * scalar_size) : 0;
        layout.shape.push_back(extent);
        layout.strides.push_back(stride);
        if (tensor.size() > 0)
            layout.size += static_cast<size_t>(extent - 1) * static_cast<size_t>(stride);
    }
    if (tensor.ndim() == 0)
    {
        layout.shape = {1};
        layout.strides = {0};
    }
    if (FindTensorScalar(tensor.dtype()).is_complex)
    {
        layout.shape.push_back(2);
        layout.strides.push_back(static_cast<int32_t>(scalar_size / 2));
    }
    return layout;
}

void RequirePackedElements(const ByteLayout& layout, const DataType& dtype)
{
    int32_t packed_stride = static_cast<int32_t>(DataType{dtype.scalar_type}.GetSize());
    const size_t element_axes = dtype.GetShape().size();
    for (size_t offset = 1; offset <= element_axes; ++offset)
    {
        const size_t axis = layout.shape.size() - offset;
        const bool is_packed = layout.shape[axis] <= 1 || layout.strides[axis] == packed_stride;
        if (!is_packed)
            throw ArgumentError(
                "The components of each {} must be next to each other in memory", dtype.GetName()
            );
        packed_stride *= layout.shape[axis];
    }
}

struct TensorElements {
    DataType dtype;
    ByteLayout layout;
    std::vector<int32_t> shape;
    std::vector<int32_t> strides;
};

TensorElements DescribeElements(const SharedTensor& tensor, const std::optional<DataType>& dtype)
{
    const TensorScalar scalar = FindTensorScalar(tensor.dtype());
    const ScalarType scalar_type = scalar.type;
    const DataType element = dtype.value_or(scalar.GetDefaultElement());
    const bool has_same_scalars =
        element.kind != ElementKind::Struct && element.scalar_type == scalar_type;
    if (!has_same_scalars)
        throw ArgumentError(
            "A tensor of {} cannot become an array of {}",
            DataType{scalar_type}.GetName(),
            element.GetName()
        );

    const ByteLayout layout = DescribeBytes(tensor);
    const std::vector<int32_t> shape = RemoveElementAxes(layout.shape, element);
    RequirePackedElements(layout, element);

    std::vector<int32_t> strides = layout.strides;
    strides.resize(shape.size());
    return {element, layout, shape, strides};
}

uint64_t LocateTensor(const SharedTensor& tensor)
{
    return reinterpret_cast<uintptr_t>(tensor.data());
}

nb::object RequestCapsule(nb::handle source, const nb::dict& options)
{
    try
    {
        const nb::tuple newest_version = nb::make_tuple(1, 0);
        return source.attr("__dlpack__")(**options, "max_version"_a = newest_version);
    }
    catch (nb::python_error& error)
    {
        if (!error.matches(PyExc_TypeError))
            throw;
    }
    return source.attr("__dlpack__")(**options);
}

struct RetainedTensor {
    std::shared_ptr<const SharedTensor> tensor;
    bool is_read_only;
};

RetainedTensor RetainTensor(const nb::object& capsule)
{
    nb::ndarray<> writable;
    if (nb::try_cast(capsule, writable))
        return {RetainPythonValue(SharedTensor(writable)), false};
    return {RetainPythonValue(nb::cast<SharedTensor>(capsule)), true};
}

nb::object ViewHostTensor(const SharedTensor& tensor, const TensorScalar& scalar)
{
    std::vector<size_t> shape;
    std::vector<int64_t> strides;
    for (size_t axis = 0; axis < tensor.ndim(); ++axis)
    {
        shape.push_back(tensor.shape(axis));
        strides.push_back(tensor.stride(axis));
    }

    const bool is_bfloat16 = scalar.type == ScalarType::BFloat16;
    const nb::ndarray<nb::numpy, nb::ro> view(
        tensor.data(),
        shape.size(),
        shape.data(),
        nb::none(),
        strides.data(),
        is_bfloat16 ? FindDlpackDtype(dtype_for<uint16_t>) : tensor.dtype()
    );
    return nb::cast(view, nb::rv_policy::reference);
}

nb::object SplitComplexValues(nb::handle values)
{
    const nb::module_ numpy = nb::module_::import_("numpy");
    const nb::object parts = nb::make_tuple(values.attr("real"), values.attr("imag"));
    return numpy.attr("stack")(parts, "axis"_a = -1);
}

AnyArray CopyHostTensor(
    nb::handle source,
    const std::optional<DataType>& dtype,
    const Stream& stream
)
{
    const SharedTensor tensor = nb::cast<SharedTensor>(source);
    const TensorScalar scalar = FindTensorScalar(tensor.dtype());
    const nb::object stored = ViewHostTensor(tensor, scalar);

    const nb::object values =
        scalar.is_complex ? SplitComplexValues(stored) : DecodeElements(stored, {scalar.type});
    return CreateArray(values, dtype.value_or(scalar.GetDefaultElement()), stream);
}

struct ImportedArray {
    AnyArray array;
    bool is_shared;
    bool is_read_only;
};

bool HasReversedAxes(const SharedTensor& tensor)
{
    for (size_t axis = 0; axis < tensor.ndim(); ++axis)
    {
        if (tensor.stride(axis) < 0)
            return true;
    }
    return false;
}

ImportedArray ImportHostTensor(
    nb::handle source,
    const std::optional<DataType>& dtype,
    const Stream& stream
)
{
    const auto [tensor, is_read_only] = RetainTensor(RequestCapsule(source, {}));
    if (HasReversedAxes(*tensor))
        return {CopyHostTensor(source, dtype, stream), false, false};

    const TensorElements elements = DescribeElements(*tensor, dtype);
    const Buffer buffer = cpu::WrapBuffer(
        stream.GetDevice(), const_cast<void*>(tensor->data()), elements.layout.size, tensor
    );
    return {
        AnyArray(buffer, elements.dtype, elements.shape, elements.strides, 0), true, is_read_only
    };
}

ImportedArray ImportDriverTensor(
    nb::handle source,
    const std::optional<DataType>& dtype,
    const Stream& stream
)
{
    nb::dict options;
    options["stream"] = cuda::GetImportStreamHandle(stream);
    const auto [tensor, is_read_only] = RetainTensor(RequestCapsule(source, options));
    const TensorElements elements = DescribeElements(*tensor, dtype);
    if (elements.layout.size == 0)
        return {Empty(elements.shape, elements.dtype, stream.GetDevice()), true, false};

    const cuda::ImportedMemory memory =
        cuda::ImportMemory(stream, LocateTensor(*tensor), elements.layout.size, tensor);
    return {
        AnyArray(memory.buffer, elements.dtype, elements.shape, elements.strides, memory.offset),
        memory.is_shared,
        is_read_only
    };
}

AnyArray ShareOrCopy(const ImportedArray& imported, std::optional<bool> copy, const Stream& stream)
{
    if (!imported.is_shared && copy == false)
        throw nb::buffer_error("The device cannot map this memory, which needs a copy");
    if (!imported.is_shared)
        return imported.array;
    if (copy == true)
        return Clone(imported.array, stream);
    if (imported.is_read_only)
        throw nb::buffer_error("The tensor is read-only, pass copy=True to import a copy");
    return imported.array;
}

void OrderConsumer(const Device& device, const nb::object& stream)
{
    constexpr int64_t unordered = -1;
    if (stream.is_none())
    {
        const nb::gil_scoped_release unlocked;
        device.Synchronize();
        return;
    }

    const int64_t handle = nb::cast<int64_t>(stream);
    if (handle == unordered)
        return;

    const nb::gil_scoped_release unlocked;
    cuda::WaitForDevice(static_cast<uint64_t>(handle), device);
}

struct DlpackRequest {
    nb::object stream;
    nb::dict version;
    std::optional<bool> copy;
    std::optional<std::tuple<int, int>> device;
    bool wants_host;
};

DlpackRequest ReadRequest(const nb::kwargs& options)
{
    const auto find = [&](const char* name) {
        return options.contains(name) ? nb::object(options[name]) : nb::none();
    };
    DlpackRequest request = {find("stream"), {}, {}, {}, false};
    if (options.contains("max_version"))
        request.version["max_version"] = options["max_version"];
    if (const nb::object copy = find("copy"); !copy.is_none())
        request.copy = nb::cast<bool>(copy);
    if (const nb::object device = find("dl_device"); !device.is_none())
        request.device = nb::cast<std::tuple<int, int>>(device);
    request.wants_host = request.device && std::get<0>(*request.device) == nb::device::cpu::value;
    return request;
}

struct ExportedElements {
    void* data;
    nb::object owner;
};

ExportedElements ExportElements(const AnyArray& array, const nb::object& stream)
{
    if (array.GetSize() == 0)
        return {nullptr, nb::none()};

    OrderConsumer(array.GetDevice(), stream);
    if (array.GetDevice().GetBackendKind() == BackendKind::Cpu)
        return {reinterpret_cast<void*>(array.GetPtr()), OwnCopy(array.GetBuffer())};

    const cuda::MappedBuffer mapped(array.GetBuffer());
    return {reinterpret_cast<void*>(mapped.GetPtr() + array.GetOffset()), OwnCopy(mapped)};
}

nb::object ExportHostCopy(const AnyArray& array, const DlpackRequest& request)
{
    const nb::object stored = ReadElements(array, array.GetDevice().GetStream());
    const auto values = nb::cast<nb::ndarray<nb::c_contig, nb::device::cpu>>(stored);

    std::vector<size_t> shape;
    for (size_t axis = 0; axis < values.ndim(); ++axis)
        shape.push_back(values.shape(axis));
    const nb::ndarray<nb::array_api> tensor(
        values.data(),
        shape.size(),
        shape.data(),
        stored,
        nullptr,
        FindDlpackDtype(array.GetDtype())
    );
    return nb::cast(tensor).attr("__dlpack__")(**request.version);
}

nb::object ExportMemory(
    const AnyArray& array,
    const DlpackDevice& device,
    const DlpackRequest& request
)
{
    const nb::dlpack::dtype dtype = FindDlpackDtype(array.GetDtype());
    const TensorLayout layout = DescribeTensor(array);
    for (const int64_t stride : layout.strides)
    {
        if (stride < 0)
            throw nb::buffer_error("DLPack cannot share reversed axes, call array.contiguous()");
    }

    const ExportedElements elements = ExportElements(array, request.stream);
    const nb::ndarray<nb::array_api> tensor(
        elements.data,
        layout.shape.size(),
        layout.shape.data(),
        elements.owner,
        layout.strides.data(),
        dtype,
        device.type,
        device.ordinal
    );
    return nb::cast(tensor).attr("__dlpack__")(**request.version);
}

}  // namespace

nb::tuple DescribeDlpackDevice(const AnyArray& array)
{
    const auto [type, ordinal] = RequireDlpackDevice(array.GetDevice());
    return nb::make_tuple(type, ordinal);
}

nb::object ExportDlpack(const AnyArray& array, const nb::kwargs& options)
{
    const DlpackRequest request = ReadRequest(options);
    if (request.wants_host && array.GetDevice().GetBackendKind() != BackendKind::Cpu)
    {
        if (request.copy == false)
            throw nb::buffer_error("Reaching the host needs a copy");
        return ExportHostCopy(array, request);
    }

    const DlpackDevice device = RequireDlpackDevice(array.GetDevice());
    if (request.device && *request.device != std::tuple(device.type, device.ordinal))
        throw nb::buffer_error("The array is on another device, call array.to(device) first");
    if (request.copy == true)
        return ExportMemory(Clone(array, array.GetDevice().GetStream()), device, request);
    return ExportMemory(array, device, request);
}

nb::typed<nb::dict, nb::str, nb::any> DescribeCudaArray(const AnyArray& array)
{
    if (!cuda::FindDriver(array.GetDevice()))
        throw nb::attribute_error("__cuda_array_interface__");

    const TensorLayout layout = DescribeTensor(array);
    const DataType scalar = {array.GetDtype().scalar_type};
    nb::list strides;
    for (const int64_t stride : layout.strides)
        strides.append(stride * static_cast<int64_t>(scalar.GetSize()));

    const uint64_t address =
        array.GetSize() > 0 ? cuda::MappedBuffer(array.GetBuffer()).GetPtr() + array.GetOffset()
                            : 0;
    {
        const nb::gil_scoped_release unlocked;
        array.GetDevice().Synchronize();
    }
    nb::dict description;
    description["version"] = 3;
    description["shape"] = nb::tuple(nb::cast(layout.shape));
    description["strides"] = nb::tuple(strides);
    description["typestr"] = DescribeNumpyDtype(scalar).attr("str");
    description["data"] = nb::make_tuple(address, false);
    return description;
}

AnyArray ImportDlpack(
    nb::handle source,
    const std::optional<DtypeArgument>& dtype,
    const std::optional<DeviceArgument>& device,
    const std::optional<Stream>& stream,
    std::optional<bool> copy
)
{
    const bool must_share = copy == false;
    const auto [device_type, ordinal] =
        nb::cast<std::tuple<int, int>>(source.attr("__dlpack_device__")());
    if (device_type == nb::device::cpu::value)
    {
        const Device target = ChooseDevice(device, stream);
        const Stream chosen = ChooseStream(stream, target);
        if (target.GetBackendKind() == BackendKind::Cpu)
            return ShareOrCopy(ImportHostTensor(source, dtype, chosen), copy, chosen);

        if (must_share)
            throw nb::buffer_error("Host tensors need a copy to reach a device");
        return CopyHostTensor(source, dtype, chosen);
    }
    const bool is_hip = device_type == nb::device::rocm::value;
    if (device_type != nb::device::cuda::value && !is_hip)
        throw UnsupportedError("Cannot read tensors on DLPack device type {}", device_type);

    const BackendKind driver = is_hip ? BackendKind::Hip : BackendKind::Cuda;
    const Device target =
        device || stream ? ChooseDevice(device, stream) : cuda::FindDevice(ordinal, driver);
    const bool holds_tensor =
        cuda::FindDriver(target) == driver && cuda::FindOrdinal(target) == ordinal;
    const Stream chosen = ChooseStream(stream, target);
    if (holds_tensor)
        return ShareOrCopy(ImportDriverTensor(source, dtype, chosen), copy, chosen);

    if (must_share)
        throw nb::buffer_error("The tensor is on another device, which needs a copy");
    const Device owner = cuda::FindDevice(ordinal, driver);
    return ImportDriverTensor(source, dtype, owner.GetStream()).array.To(chosen);
}

}  // namespace chrono_compute::python

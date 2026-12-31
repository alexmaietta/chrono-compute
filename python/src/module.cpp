// SPDX-License-Identifier: BSD-3-Clause

#include <algorithm>
#include <array>
#include <cstdint>
#include <filesystem>
#include <optional>
#include <string>
#include <utility>
#include <variant>
#include <vector>

#include <nanobind/nanobind.h>
#include <nanobind/stl/filesystem.h>
#include <nanobind/stl/optional.h>
#include <nanobind/stl/string.h>
#include <nanobind/stl/variant.h>
#include <nanobind/stl/vector.h>

#include "array/host_values.h"
#include "bindings.h"
#include "chrono_compute/python/structures.h"
#include "chrono_compute/runtime/array/AnyArray.h"
#include "chrono_compute/runtime/array/IndexedArray.h"
#include "chrono_compute/runtime/core/Error.h"
#include "chrono_compute/runtime/core/KernelCache.h"
#include "chrono_compute/runtime/device/Device.h"
#include "chrono_compute/runtime/device/Stream.h"
#include "chrono_compute/runtime/module/KernelHeaders.h"
#include "chrono_compute/runtime/module/Launch.h"
#include "chrono_compute/runtime/module/Map.h"
#include "chrono_compute/runtime/module/Module.h"
#include "chrono_compute/runtime/module/SpatialStructure.h"
#include "chrono_compute/runtime/texture/Texture.h"

namespace nb = nanobind;
using namespace nb::literals;

namespace chrono_compute::python {

namespace {

using DimArgument = std::variant<uint32_t, std::vector<uint32_t>>;

std::array<uint32_t, 3> ToDim(const DimArgument& dim)
{
    if (const uint32_t* length = std::get_if<uint32_t>(&dim))
        return {*length, 1, 1};

    const std::vector<uint32_t>& extents = std::get<std::vector<uint32_t>>(dim);
    constexpr size_t max_axes = 3;
    if (extents.empty() || extents.size() > max_axes)
        throw ArgumentError(
            "A launch has one to three dimensions but was given {}", extents.size()
        );
    std::array<uint32_t, 3> launch_dim = {1, 1, 1};
    std::copy(extents.begin(), extents.end(), launch_dim.begin());
    return launch_dim;
}

std::optional<SpatialStructure> FindStructure(nb::handle input)
{
    const nb::object describe = nb::getattr(input, "__spatial_structure__", nb::none());
    if (describe.is_none())
        return std::nullopt;
    return nb::cast<SpatialStructure>(describe());
}

std::vector<HeldResource> ListTextures(nb::handle value)
{
    std::vector<HeldResource> textures;
    const nb::object found =
        nb::module_::import_("chrono_compute._structs").attr("list_textures")(value);
    for (nb::handle texture : found)
        textures.push_back(nb::cast<const Texture&>(texture));
    return textures;
}

KernelArgument ConvertStruct(const ParameterType& type, nb::handle input)
{
    if (nb::isinstance<nb::bytes>(input))
    {
        const nb::bytes bytes = nb::borrow<nb::bytes>(input);
        return KernelArgument(type, bytes.c_str(), bytes.size());
    }

    const std::optional<DataType> dtype = FindDtypeAttribute(input);
    if (!dtype)
        throw ArgumentError(
            "Struct parameters take a struct instance or bytes in their Slang layout"
        );
    const nb::bytes bytes = nb::cast<nb::bytes>(ToNumpyElement(input, *dtype).attr("tobytes")());
    return KernelArgument(
        {ParameterKind::Value, *dtype}, bytes.c_str(), bytes.size(), ListTextures(input)
    );
}

KernelArgument ConvertValue(const ParameterType& type, nb::handle input)
{
    if (const std::optional<SpatialStructure> structure = FindStructure(input))
        return KernelArgument(*structure);
    if (type.dtype.kind == ElementKind::Struct)
        return ConvertStruct(type, input);

    const nb::object values = EncodeElements(input, type.dtype);
    const nb::bytes bytes = nb::cast<nb::bytes>(values.attr("tobytes")());
    return KernelArgument(type, bytes.c_str(), bytes.size());
}

template <typename Kind>
KernelArgument ConvertTexture(
    const KernelParameter& parameter,
    nb::handle input,
    const char* python_name
)
{
    if (!nb::isinstance<Kind>(input))
        throw ArgumentError(
            "Parameter {} takes {}, pass a {}",
            parameter.name,
            parameter.type.GetName(),
            python_name
        );
    return KernelArgument(nb::cast<const Kind&>(input));
}

KernelArgument ConvertIndexedArray(const KernelParameter& parameter, nb::handle input)
{
    if (!nb::isinstance<IndexedArray>(input))
        throw ArgumentError(
            "Parameter {} takes {}, pass an indexedarray", parameter.name, parameter.type.GetName()
        );
    return KernelArgument(nb::cast<const IndexedArray&>(input));
}

KernelArgument ConvertArray(const KernelParameter& parameter, nb::handle input)
{
    if (nb::isinstance<KernelArgument>(input))
        return nb::cast<const KernelArgument&>(input);
    if (!nb::isinstance<AnyArray>(input))
        throw ArgumentError(
            "Parameter {} takes {}, pass an array", parameter.name, parameter.type.GetName()
        );
    const AnyArray& array = nb::cast<const AnyArray&>(input);
    const bool takes_pointer = parameter.type.kind == ParameterKind::Pointer;
    return takes_pointer ? KernelArgument::PointTo(array) : KernelArgument(array);
}

KernelArgument ConvertArgument(const KernelParameter& parameter, nb::handle input)
{
    switch (parameter.type.kind)
    {
    case ParameterKind::Value:
        return ConvertValue(parameter.type, input);
    case ParameterKind::Pointer:
    case ParameterKind::Array:
    case ParameterKind::GradArray:
    case ParameterKind::AppendArray:
        return ConvertArray(parameter, input);
    case ParameterKind::IndexedArray:
        return ConvertIndexedArray(parameter, input);
    case ParameterKind::Texture1D:
        return ConvertTexture<Texture1D>(parameter, input, "Texture1D");
    case ParameterKind::Texture2D:
        return ConvertTexture<Texture2D>(parameter, input, "Texture2D");
    case ParameterKind::Texture3D:
        return ConvertTexture<Texture3D>(parameter, input, "Texture3D");
    case ParameterKind::TextureCube:
        return ConvertTexture<TextureCube>(parameter, input, "TextureCube");
    }
    throw ArgumentError("Parameter {} has an unknown kind", parameter.name);
}

Device FindDevice(const std::vector<nb::object>& inputs, const std::optional<Stream>& stream)
{
    for (const nb::object& input : inputs)
    {
        if (nb::isinstance<AnyArray>(input))
            return nb::cast<const AnyArray&>(input).GetDevice();
        if (nb::isinstance<IndexedArray>(input))
            return nb::cast<const IndexedArray&>(input).GetDevice();
        if (nb::isinstance<KernelArgument>(input))
            return *nb::cast<const KernelArgument&>(input).GetDevice();
        if (nb::isinstance<Texture>(input))
            return nb::cast<const Texture&>(input).GetDevice();
        if (const std::optional<SpatialStructure> structure = FindStructure(input))
            return structure->GetDevice();
    }
    return ChooseDevice(std::nullopt, stream);
}

ParameterType DescribeInput(nb::handle input)
{
    if (nb::isinstance<KernelArgument>(input))
        return nb::cast<const KernelArgument&>(input).GetType();
    if (nb::isinstance<AnyArray>(input))
        return KernelArgument(nb::cast<const AnyArray&>(input)).GetType();
    if (nb::isinstance<IndexedArray>(input))
        return KernelArgument(nb::cast<const IndexedArray&>(input)).GetType();
    if (nb::isinstance<Texture1D>(input))
        return KernelArgument(nb::cast<const Texture1D&>(input)).GetType();
    if (nb::isinstance<Texture2D>(input))
        return KernelArgument(nb::cast<const Texture2D&>(input)).GetType();
    if (nb::isinstance<Texture3D>(input))
        return KernelArgument(nb::cast<const Texture3D&>(input)).GetType();
    if (nb::isinstance<TextureCube>(input))
        return KernelArgument(nb::cast<const TextureCube&>(input)).GetType();
    if (const std::optional<SpatialStructure> structure = FindStructure(input))
        return KernelArgument(*structure).GetType();

    if (nb::isinstance<nb::bool_>(input))
        return {ParameterKind::Value, dtype_for<Bool>};
    if (nb::isinstance<nb::int_>(input))
        return {ParameterKind::Value, dtype_for<int32_t>};
    if (nb::isinstance<nb::float_>(input))
        return {ParameterKind::Value, dtype_for<float>};
    if (const std::optional<DataType> dtype = FindDtypeAttribute(input))
        return {ParameterKind::Value, *dtype};

    throw ArgumentError(
        "Generic kernels infer their type arguments from arrays, textures, numbers and structs, "
        "not {}",
        nb::cast<std::string>(nb::type_name(input.type()))
    );
}

KernelLaunch PrepareLaunch(
    const Kernel& kernel,
    const DimArgument& dim,
    const std::vector<nb::object>& inputs,
    const std::optional<AnyArray>& count
)
{
    if (kernel.IsGeneric())
    {
        std::vector<ParameterType> input_types;
        for (const nb::object& input : inputs)
            input_types.push_back(DescribeInput(input));
        return PrepareLaunch(
            kernel.Specialize(kernel.InferTypeArguments(input_types)), dim, inputs, count
        );
    }

    const std::vector<KernelParameter>& parameters = kernel.GetParameters();
    if (inputs.size() != parameters.size())
        throw ArgumentError(
            "{} takes {} arguments but was given {}",
            kernel.GetName(),
            parameters.size(),
            inputs.size()
        );

    std::vector<KernelArgument> arguments;
    for (size_t index = 0; index < inputs.size(); ++index)
        arguments.push_back(ConvertArgument(parameters[index], inputs[index]));

    const LaunchSize largest = ToDim(dim);
    return {
        kernel, count ? LimitLaunch(largest, Array<int32_t>(*count)) : largest, std::move(arguments)
    };
}

void LaunchKernel(
    const Kernel& kernel,
    const DimArgument& dim,
    const std::vector<nb::object>& inputs,
    const std::optional<Stream>& stream,
    const std::optional<AnyArray>& count
)
{
    const KernelLaunch launch = PrepareLaunch(kernel, dim, inputs, count);
    Launch(
        launch.kernel,
        launch.dim,
        launch.arguments,
        ChooseStream(stream, FindDevice(inputs, stream))
    );
}

Device FindLaunchDevice(
    const std::vector<KernelLaunch>& launches,
    const std::optional<Stream>& stream
)
{
    for (const KernelLaunch& launch : launches)
        for (const KernelArgument& argument : launch.arguments)
            if (const std::optional<Device> device = argument.GetDevice())
                return *device;
    return ChooseDevice(std::nullopt, stream);
}

AnyArray MapInputs(
    const MapFunction& function,
    const nb::args& inputs,
    const std::optional<AnyArray>& out,
    const std::optional<Stream>& stream
)
{
    std::vector<nb::object> listed;
    std::vector<KernelArgument> arguments;
    for (const nb::handle input : inputs)
    {
        const KernelParameter parameter = {"input", DescribeInput(input), 0};
        listed.push_back(nb::borrow(input));
        arguments.push_back(ConvertArgument(parameter, input));
    }

    const Stream chosen = ChooseStream(stream, FindDevice(listed, stream));
    if (!out)
        return Map(function, arguments, chosen);

    Map(function, arguments, *out, chosen);
    return *out;
}

std::string FindCallerModuleName()
{
    const nb::object caller = nb::module_::import_("sys").attr("_getframe")(0);
    return nb::cast<std::string>(caller.attr("f_globals")["__name__"]);
}

void BindModule(nb::module_& module)
{
    nb::enum_<KernelMode>(module, "KernelMode")
        .value("RELEASE", KernelMode::Release)
        .value("DEBUG", KernelMode::Debug);
    module.def("get_kernel_mode", &GetKernelMode);
    module.def("set_kernel_mode", &SetKernelMode, "mode"_a);

    nb::class_<Kernel>(module, "Kernel")
        .def_prop_ro("name", &Kernel::GetName)
        .def_prop_ro(
            "block_shape",
            [](const Kernel& kernel) {
                const std::array<uint32_t, 3>& shape = kernel.GetBlockShape();
                return nb::typed<nb::tuple, int, int, int>(
                    nb::make_tuple(shape[0], shape[1], shape[2])
                );
            }
        )
        .def_prop_ro("is_generic", &Kernel::IsGeneric)
        .def_prop_ro("is_differentiable", &Kernel::IsDifferentiable)
        .def_prop_ro("type_parameters", &Kernel::GetTypeParameters)
        .def_prop_ro("parameters", &Kernel::GetParameters)
        .def("infer_type_arguments", &Kernel::InferTypeArguments, "argument_types"_a)
        .def("specialize", &Kernel::Specialize, "type_arguments"_a)
        .def("get_backward", &Kernel::GetBackward)
        .def("__repr__", [](const Kernel& kernel) { return "Kernel(" + kernel.GetName() + ")"; });

    nb::class_<Module>(module, "Module")
        .def(
            "__init__",
            [](Module* self,
               const std::string& source,
               std::vector<std::filesystem::path> include_directories,
               std::optional<std::string> name,
               const std::vector<DataType>& structs) {
                const std::string module_name = name ? *name : FindCallerModuleName();
                new (self) Module(source, std::move(include_directories), module_name, structs);
            },
            "source"_a,
            "include_directories"_a = std::vector<std::filesystem::path>{},
            "name"_a = nb::none(),
            "structs"_a = std::vector<DataType>{},
            nb::sig(
                "def __init__(self, source: str, include_directories: "
                "Sequence[str | os.PathLike[str]] = [], name: str | None = None, "
                "structs: Sequence[DataType | type] = []) -> None"
            )
        )
        .def_prop_ro("name", &Module::GetName)
        .def_prop_ro("kernels", &Module::GetKernels)
        .def("get_kernel", &Module::GetKernel, "name"_a);

    nb::class_<KernelArgument>(module, "KernelArgument")
        .def(nb::init<const AnyArray&, std::vector<HeldResource>>(), "array"_a, "resources"_a)
        .def_prop_ro("type", &KernelArgument::GetType)
        .def_prop_ro("resources", &KernelArgument::GetResources)
        .def_prop_ro("textures", &KernelArgument::GetTextures);

    nb::class_<KernelLaunch>(module, "KernelLaunch")
        .def(
            "__init__",
            [](KernelLaunch* launch,
               const Kernel& kernel,
               const DimArgument& dim,
               const std::vector<nb::object>& inputs,
               const std::optional<AnyArray>& count) {
                new (launch) KernelLaunch(PrepareLaunch(kernel, dim, inputs, count));
            },
            "kernel"_a,
            "dim"_a,
            "inputs"_a = std::vector<nb::object>{},
            "count"_a = nb::none()
        )
        .def_ro("kernel", &KernelLaunch::kernel);

    module.def(
        "launch",
        &LaunchKernel,
        "kernel"_a,
        "dim"_a,
        "inputs"_a = std::vector<nb::object>{},
        "stream"_a = nb::none(),
        "count"_a = nb::none()
    );
    module.def(
        "launch_together",
        [](const std::vector<KernelLaunch>& launches, const std::optional<Stream>& stream) {
            LaunchTogether(launches, ChooseStream(stream, FindLaunchDevice(launches, stream)));
        },
        "launches"_a,
        "stream"_a = nb::none()
    );
    module.def(
        "map",
        [](const std::string& function,
           const nb::args& inputs,
           const std::string& source,
           const std::vector<std::filesystem::path>& include_directories,
           const std::vector<DataType>& structs,
           const std::optional<AnyArray>& out,
           const std::optional<Stream>& stream) {
            return MapInputs({function, source, include_directories, structs}, inputs, out, stream);
        },
        "function"_a,
        "inputs"_a,
        nb::kw_only(),
        "source"_a = "",
        "include_directories"_a = std::vector<std::filesystem::path>{},
        "structs"_a = std::vector<DataType>{},
        "out"_a = nb::none(),
        "stream"_a = nb::none(),
        nb::sig(
            "def map(function: str, *inputs: typing.Any, source: str = '', "
            "include_directories: Sequence[str | os.PathLike[str]] = [], "
            "structs: Sequence[DataType | type] = [], out: array | None = None, "
            "stream: Stream | None = None) -> array"
        )
    );
}

void BindKernelCache(nb::module_& module)
{
    module.def("get_kernel_cache_directory", &GetKernelCacheDirectory);
    module.def(
        "set_kernel_cache_directory",
        &SetKernelCacheDirectory,
        "directory"_a,
        nb::sig("def set_kernel_cache_directory(directory: str | os.PathLike[str]) -> None")
    );
    module.def("get_kernel_cache_size_limit", &GetKernelCacheSizeLimit);
    module.def("set_kernel_cache_size_limit", &SetKernelCacheSizeLimit, "bytes"_a);
    module.def("clear_kernel_cache", &ClearKernelCache);
}

void BindStructures(nb::module_& module)
{
    nb::class_<StructureContents>(module, "StructureContents")
        .def_ro("arrays", &StructureContents::arrays)
        .def_ro("revisions", &StructureContents::revisions);
    nb::class_<SpatialStructure>(module, "SpatialStructure")
        .def(StructureMembers())
        .def("list_contents", &SpatialStructure::ListContents);
}

}  // namespace

void BindModules(nb::module_& module)
{
    BindModule(module);
    BindKernelCache(module);
    BindStructures(module);
    module.def("add_kernel_header", &AddKernelHeader, "path"_a, "text"_a);
}

}  // namespace chrono_compute::python

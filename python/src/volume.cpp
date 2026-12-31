// SPDX-License-Identifier: BSD-3-Clause

#include <array>
#include <cstdint>
#include <filesystem>
#include <optional>
#include <string>
#include <variant>
#include <vector>

#include <nanobind/nanobind.h>
#include <nanobind/stl/array.h>
#include <nanobind/stl/filesystem.h>
#include <nanobind/stl/optional.h>
#include <nanobind/stl/string.h>
#include <nanobind/stl/variant.h>
#include <nanobind/stl/vector.h>

#include "array/host_values.h"
#include "bindings.h"
#include "chrono_compute/python/structures.h"
#include "chrono_compute/runtime/core/Error.h"
#include "chrono_compute/spatial/volume/Volume.h"

namespace nb = nanobind;
using namespace nb::literals;

namespace chrono_compute::python {

namespace {

using VoxelSize = std::variant<float, Vec3>;
using Bound = std::array<double, 3>;
using CodecArgument = std::variant<VolumeCodec, std::string>;

Vec3 ToVoxelSize(const VoxelSize& voxel_size)
{
    if (const float* size = std::get_if<float>(&voxel_size))
        return {*size, *size, *size};
    return std::get<Vec3>(voxel_size);
}

template <typename Scalar>
Vector<Scalar, 3> ToCorner(const Bound& bound)
{
    return {
        static_cast<Scalar>(bound[0]), static_cast<Scalar>(bound[1]), static_cast<Scalar>(bound[2])
    };
}

template <typename Scalar>
VolumeValue ToVolumeVector(const std::vector<Scalar>& values)
{
    if (values.size() == 3)
        return Vector<Scalar, 3>{values[0], values[1], values[2]};
    return Vector<Scalar, 4>{values[0], values[1], values[2], values[3]};
}

std::optional<VolumeValue> ToNumpyValue(nb::handle value)
{
    const std::string dtype = nb::cast<std::string>(value.attr("dtype").attr("name"));
    const std::vector<int64_t> shape = nb::cast<std::vector<int64_t>>(value.attr("shape"));
    const nb::object item = value.attr("tolist")();

    if (shape.empty() && dtype == "int32")
        return nb::cast<int32_t>(item);
    if (shape.empty() && dtype == "uint32")
        return nb::cast<uint32_t>(item);
    if (shape.empty() && dtype == "int64")
        return nb::cast<int64_t>(item);
    if (shape.empty() && dtype == "float32")
        return nb::cast<float>(item);
    if (shape.empty() && dtype == "float64")
        return nb::cast<double>(item);

    const bool is_vector = shape.size() == 1 && (shape[0] == 3 || shape[0] == 4);
    if (is_vector && dtype == "float32")
        return ToVolumeVector(nb::cast<std::vector<float>>(item));
    if (is_vector && dtype == "float64")
        return ToVolumeVector(nb::cast<std::vector<double>>(item));
    return std::nullopt;
}

VolumeValue ToVolumeValue(nb::handle value)
{
    std::optional<VolumeValue> numpy_value;
    if (nb::hasattr(value, "dtype") && nb::hasattr(value, "shape"))
        numpy_value = ToNumpyValue(value);
    if (numpy_value)
        return *numpy_value;

    const bool is_int = nb::isinstance<nb::int_>(value) && !nb::isinstance<nb::bool_>(value);
    if (is_int)
        return nb::cast<int32_t>(value);
    if (nb::isinstance<nb::float_>(value))
        return nb::cast<float>(value);

    const bool is_sequence = nb::isinstance<nb::sequence>(value) && !nb::isinstance<nb::str>(value);
    const size_t length = is_sequence ? nb::len(value) : 0;
    if (length == 3 || length == 4)
        return ToVolumeVector(nb::cast<std::vector<float>>(value));

    throw ArgumentError(
        "A volume background is an int, a float, three or four floats, or a NumPy scalar or vector "
        "of a volume value type, not {}",
        nb::cast<std::string>(nb::type_name(value.type()))
    );
}

std::optional<VolumeValue> ToBackground(nb::handle value)
{
    if (value.is_none())
        return std::nullopt;
    return ToVolumeValue(value);
}

VolumeTransform ToTransform(
    const std::optional<VoxelSize>& voxel_size,
    const Vec3& translation,
    const std::optional<Mat33>& transform
)
{
    if (voxel_size && transform)
        throw ArgumentError("Only one of 'voxel_size' or 'transform' must be provided");
    if (voxel_size)
        return VolumeTransform::FromVoxelSize(ToVoxelSize(*voxel_size), translation);
    if (!transform)
        throw ArgumentError("Either 'voxel_size' or 'transform' must be provided");

    return {*transform, translation};
}

struct Placement {
    AnyArray points;
    Stream stream;
};

Placement PlacePoints(
    const AnyArray& points,
    const std::optional<Device>& device,
    const std::optional<Stream>& stream
)
{
    const Stream chosen = ChooseStream(stream, device.value_or(points.GetDevice()));

    const bool is_elsewhere = chosen.GetDevice() != points.GetDevice();
    return {is_elsewhere ? points.To(chosen) : points, chosen};
}

DataType ChooseDenseDtype(nb::handle background)
{
    if (nb::hasattr(background, "__len__"))
        return dtype_for<Vec3>;
    if (nb::isinstance<nb::int_>(background))
        return dtype_for<int32_t>;
    return dtype_for<float>;
}

VolumeValue ToDenseBackground(nb::handle background, const DataType& dtype)
{
    if (dtype == dtype_for<Vec3>)
        return nb::cast<Vec3>(background);
    if (dtype == dtype_for<int32_t>)
        return nb::cast<int32_t>(background);
    return nb::cast<float>(background);
}

Volume LoadFromNumpy(
    nb::handle ndarray,
    const Vec3& min_world,
    const VoxelSize& voxel_size,
    nb::handle background,
    const std::optional<DeviceArgument>& device,
    const std::optional<Stream>& stream
)
{
    const Stream chosen = ChooseStream(stream, ChooseDevice(device, stream));
    const DataType dtype = ChooseDenseDtype(background);
    const AnyArray values = CreateArray(ndarray, dtype, chosen);

    return Volume::FromDense(
        values, min_world, ToVoxelSize(voxel_size), ToDenseBackground(background, dtype), chosen
    );
}

void ConstructVolume(
    Volume* created,
    const AnyArray& data,
    bool copy,
    const std::optional<Stream>& stream
)
{
    const Stream chosen = ChooseStream(stream, data.GetDevice());
    new (created) Volume(Array<uint8_t>(copy ? Clone(data, chosen) : data), chosen);
}

Volume Allocate(
    const Bound& min,
    const Bound& max,
    const VoxelSize& voxel_size,
    nb::handle bg_value,
    const Vec3& translation,
    bool points_in_world_space,
    const std::optional<DeviceArgument>& device,
    const std::optional<Stream>& stream
)
{
    const Stream chosen = ChooseStream(stream, ChooseDevice(device, stream));
    const Vec3 size = ToVoxelSize(voxel_size);
    const std::optional<VolumeValue> background = ToBackground(bg_value);

    if (points_in_world_space)
        return Volume::Allocate(
            ToCorner<float>(min), ToCorner<float>(max), size, background, translation, chosen
        );
    return Volume::Allocate(
        ToCorner<int32_t>(min), ToCorner<int32_t>(max), size, background, translation, chosen
    );
}

VolumePointOptions ToPointOptions(
    const std::optional<Array<uint32_t>>& status,
    const std::optional<Array<int32_t>>& point_mask
)
{
    VolumePointOptions options;
    options.status = status;
    options.point_mask = point_mask;
    return options;
}

Volume AllocateByTiles(
    const AnyArray& tile_points,
    const std::optional<VoxelSize>& voxel_size,
    nb::handle bg_value,
    const Vec3& translation,
    const std::optional<DeviceArgument>& device,
    const std::optional<Mat33>& transform,
    bool rebuildable,
    const std::optional<int64_t>& max_tiles,
    const std::optional<int64_t>& max_lower_nodes,
    const std::optional<int64_t>& max_upper_nodes,
    const std::optional<Array<uint32_t>>& status,
    const std::optional<Array<int32_t>>& point_mask,
    const std::optional<Stream>& stream
)
{
    const bool has_capacity = rebuildable || max_tiles || max_lower_nodes || max_upper_nodes;
    std::optional<VolumeTileCapacity> capacity;
    if (has_capacity)
        capacity = VolumeTileCapacity{max_tiles, max_lower_nodes, max_upper_nodes};

    const Placement placement = PlacePoints(tile_points, device, stream);
    return Volume::AllocateByTiles(
        placement.points,
        ToTransform(voxel_size, translation, transform),
        ToBackground(bg_value),
        placement.stream,
        capacity,
        ToPointOptions(status, point_mask)
    );
}

Volume AllocateByVoxels(
    const AnyArray& voxel_points,
    const std::optional<VoxelSize>& voxel_size,
    const Vec3& translation,
    const std::optional<DeviceArgument>& device,
    const std::optional<Mat33>& transform,
    bool rebuildable,
    const std::optional<int64_t>& max_active_voxels,
    const std::optional<int64_t>& max_leaf_nodes,
    const std::optional<int64_t>& max_lower_nodes,
    const std::optional<int64_t>& max_upper_nodes,
    const std::optional<Array<uint32_t>>& status,
    const std::optional<Array<int32_t>>& point_mask,
    const std::optional<Stream>& stream
)
{
    const bool has_capacity =
        rebuildable || max_active_voxels || max_leaf_nodes || max_lower_nodes || max_upper_nodes;
    std::optional<VolumeVoxelCapacity> capacity;
    if (has_capacity)
        capacity = VolumeVoxelCapacity{
            max_active_voxels, max_leaf_nodes, max_lower_nodes, max_upper_nodes
        };

    const Placement placement = PlacePoints(voxel_points, device, stream);
    return Volume::AllocateByVoxels(
        placement.points,
        ToTransform(voxel_size, translation, transform),
        placement.stream,
        capacity,
        ToPointOptions(status, point_mask)
    );
}

std::optional<AnyArray> Rebuild(
    Volume& volume,
    const AnyArray& points,
    const std::optional<Array<uint32_t>>& status,
    const std::optional<Array<int32_t>>& point_mask,
    const std::optional<Stream>& stream
)
{
    volume.Rebuild(
        points, ChooseStream(stream, volume.GetDevice()), ToPointOptions(status, point_mask)
    );
    return status;
}

VolumeActiveStats GetActiveStats(const Volume& volume, const std::optional<Stream>& stream)
{
    return volume.GetActiveStats(ChooseStream(stream, volume.GetDevice()));
}

VolumeCodec ToCodec(const CodecArgument& codec)
{
    if (const VolumeCodec* chosen = std::get_if<VolumeCodec>(&codec))
        return *chosen;

    const std::string& name = std::get<std::string>(codec);
    if (name == "none")
        return VolumeCodec::None;
    if (name == "zip")
        return VolumeCodec::Zip;
    if (name == "blosc")
        throw UnsupportedError("Volumes save NanoVDB files without compression or with zip");
    throw ArgumentError("A volume codec is 'none' or 'zip', not '{}'", name);
}

std::vector<uint8_t> ReadNvdbBytes(nb::handle source)
{
    const nb::object data =
        nb::hasattr(source, "read") ? source.attr("read")() : nb::borrow(source);
    const nb::bytes bytes = nb::steal<nb::bytes>(PyBytes_FromObject(data.ptr()));
    if (!bytes.is_valid())
        throw nb::python_error();

    const uint8_t* begin = static_cast<const uint8_t*>(bytes.data());
    return std::vector<uint8_t>(begin, begin + bytes.size());
}

Volume LoadFromNvdb(
    nb::handle file_or_buffer,
    const std::optional<DeviceArgument>& device,
    const std::optional<Stream>& stream
)
{
    const Stream chosen = ChooseStream(stream, ChooseDevice(device, stream));

    const bool is_path =
        nb::isinstance<nb::str>(file_or_buffer) || nb::hasattr(file_or_buffer, "__fspath__");
    if (is_path)
        return Volume::LoadFromNvdb(nb::cast<std::filesystem::path>(file_or_buffer), chosen);
    return Volume::LoadFromNvdb(ReadNvdbBytes(file_or_buffer), chosen);
}

nb::object SaveToNvdb(
    const Volume& volume,
    nb::handle path,
    const CodecArgument& codec,
    const std::optional<Stream>& stream
)
{
    const Stream chosen = ChooseStream(stream, volume.GetDevice());
    volume.SaveToNvdb(nb::cast<std::filesystem::path>(path), ToCodec(codec), chosen);
    return nb::borrow(path);
}

std::optional<Volume> LoadNextGrid(const Volume& volume, const std::optional<Stream>& stream)
{
    return volume.LoadNextGrid(ChooseStream(stream, volume.GetDevice()));
}

AnyArray GetFeatureArray(
    const Volume& volume,
    int32_t feature_index,
    const std::optional<DtypeArgument>& dtype
)
{
    const std::optional<DataType> chosen = dtype ? std::optional<DataType>(*dtype) : std::nullopt;
    return volume.GetFeatureArray(feature_index, chosen);
}

std::optional<nb::type_object> FindVolumeDtype(const Volume& volume)
{
    const std::optional<DataType> dtype = volume.GetDtype();
    if (!dtype)
        return std::nullopt;
    return FindDtypeClass(*dtype);
}

AnyArray GetTiles(
    const Volume& volume,
    const std::optional<AnyArray>& out,
    const std::optional<Stream>& stream
)
{
    const Stream chosen = ChooseStream(stream, volume.GetDevice());
    if (!out)
        return volume.GetTiles(chosen);

    volume.WriteTiles(*out, chosen);
    return *out;
}

AnyArray GetVoxels(
    const Volume& volume,
    const std::optional<AnyArray>& out,
    const std::optional<Stream>& stream
)
{
    const Stream chosen = ChooseStream(stream, volume.GetDevice());
    if (!out)
        return volume.GetVoxels(chosen);

    volume.WriteVoxels(*out, chosen);
    return *out;
}

}  // namespace

void BindVolume(nb::module_& module)
{
    const Vec3 origin = {0.0f, 0.0f, 0.0f};

    nb::class_<VolumeActiveStats>(module, "VolumeActiveStats")
        .def_ro("voxel_count", &VolumeActiveStats::voxel_count)
        .def_ro("leaf_node_count", &VolumeActiveStats::leaf_node_count)
        .def_ro("lower_node_count", &VolumeActiveStats::lower_node_count)
        .def_ro("upper_node_count", &VolumeActiveStats::upper_node_count);

    nb::class_<VolumeRebuildInfo>(module, "VolumeRebuildInfo")
        .def_ro("kind", &VolumeRebuildInfo::kind)
        .def_ro("max_voxel_count", &VolumeRebuildInfo::max_voxel_count)
        .def_ro("max_leaf_node_count", &VolumeRebuildInfo::max_leaf_node_count)
        .def_ro("max_lower_node_count", &VolumeRebuildInfo::max_lower_node_count)
        .def_ro("max_upper_node_count", &VolumeRebuildInfo::max_upper_node_count);

    nb::class_<VolumeGridInfo>(module, "VolumeGridInfo")
        .def_ro("name", &VolumeGridInfo::name)
        .def_ro("size_in_bytes", &VolumeGridInfo::size_in_bytes)
        .def_ro("grid_index", &VolumeGridInfo::grid_index)
        .def_ro("grid_count", &VolumeGridInfo::grid_count)
        .def_ro("type_str", &VolumeGridInfo::type_str)
        .def_ro("translation", &VolumeGridInfo::translation)
        .def_ro("transform_matrix", &VolumeGridInfo::transform_matrix);

    nb::class_<VolumeFeatureArrayInfo>(module, "VolumeFeatureArrayInfo")
        .def_ro("name", &VolumeFeatureArrayInfo::name)
        .def_ro("ptr", &VolumeFeatureArrayInfo::ptr)
        .def_ro("value_size", &VolumeFeatureArrayInfo::value_size)
        .def_ro("value_count", &VolumeFeatureArrayInfo::value_count)
        .def_ro("type_str", &VolumeFeatureArrayInfo::type_str);

    nb::enum_<VolumeCodec>(module, "VolumeCodec")
        .value("NONE", VolumeCodec::None)
        .value("ZIP", VolumeCodec::Zip);

    nb::class_<Volume> volume(module, "Volume");
    volume.attr("CLOSEST") = Volume::closest;
    volume.attr("LINEAR") = Volume::linear;
    volume.attr("REBUILD_SUCCESS") = Volume::rebuild_success;
    volume.attr("REBUILD_LEAF_CAPACITY_EXCEEDED") = Volume::rebuild_leaf_capacity_exceeded;
    volume.attr("REBUILD_LOWER_CAPACITY_EXCEEDED") = Volume::rebuild_lower_capacity_exceeded;
    volume.attr("REBUILD_UPPER_CAPACITY_EXCEEDED") = Volume::rebuild_upper_capacity_exceeded;
    volume.attr("REBUILD_VOXEL_CAPACITY_EXCEEDED") = Volume::rebuild_voxel_capacity_exceeded;
    volume.attr("REBUILD_INVALID_INPUT") = Volume::rebuild_invalid_input;
    volume.attr("RebuildInfo") = module.attr("VolumeRebuildInfo");
    volume.attr("ActiveStats") = module.attr("VolumeActiveStats");
    volume.attr("GridInfo") = module.attr("VolumeGridInfo");
    volume.attr("FeatureArrayInfo") = module.attr("VolumeFeatureArrayInfo");

    volume.def("__init__", &ConstructVolume, "data"_a, "copy"_a = true, "stream"_a = nb::none());
    volume.def_static(
        "allocate",
        &Allocate,
        "min"_a,
        "max"_a,
        "voxel_size"_a,
        "bg_value"_a.none() = 0.0f,
        "translation"_a = origin,
        "points_in_world_space"_a = false,
        "device"_a = nb::none(),
        "stream"_a = nb::none()
    );
    volume.def_static(
        "allocate_by_tiles",
        &AllocateByTiles,
        "tile_points"_a,
        "voxel_size"_a = nb::none(),
        "bg_value"_a.none() = 0.0f,
        "translation"_a = origin,
        "device"_a = nb::none(),
        "transform"_a = nb::none(),
        "rebuildable"_a = false,
        "max_tiles"_a = nb::none(),
        "max_lower_nodes"_a = nb::none(),
        "max_upper_nodes"_a = nb::none(),
        "status"_a = nb::none(),
        "point_mask"_a = nb::none(),
        "stream"_a = nb::none()
    );
    volume.def_static(
        "allocate_by_voxels",
        &AllocateByVoxels,
        "voxel_points"_a,
        "voxel_size"_a = nb::none(),
        "translation"_a = origin,
        "device"_a = nb::none(),
        "transform"_a = nb::none(),
        "rebuildable"_a = false,
        "max_active_voxels"_a = nb::none(),
        "max_leaf_nodes"_a = nb::none(),
        "max_lower_nodes"_a = nb::none(),
        "max_upper_nodes"_a = nb::none(),
        "status"_a = nb::none(),
        "point_mask"_a = nb::none(),
        "stream"_a = nb::none()
    );
    volume.def_static(
        "load_from_numpy",
        &LoadFromNumpy,
        "ndarray"_a,
        "min_world"_a = origin,
        "voxel_size"_a = 1.0f,
        "bg_value"_a = 0.0f,
        "device"_a = nb::none(),
        "stream"_a = nb::none()
    );
    volume.def_static(
        "load_from_nvdb",
        &LoadFromNvdb,
        "file_or_buffer"_a,
        "device"_a = nb::none(),
        "stream"_a = nb::none(),
        nb::sig(
            "def load_from_nvdb(file_or_buffer: str | os.PathLike[str] | typing.BinaryIO | "
            "collections.abc.Buffer, device: Device | str | None = None, "
            "stream: Stream | None = None) -> Volume"
        )
    );

    volume.def(
        "save_to_nvdb",
        &SaveToNvdb,
        "path"_a,
        "codec"_a = "none",
        "stream"_a = nb::none(),
        nb::sig(
            "def save_to_nvdb(self, path: str | os.PathLike[str], codec: VolumeCodec | "
            "typing.Literal['none', 'zip', 'blosc'] = 'none', stream: Stream | None = None) -> "
            "str | os.PathLike[str]"
        )
    );
    volume.def("load_next_grid", &LoadNextGrid, "stream"_a = nb::none());
    volume.def(
        "rebuild",
        &Rebuild,
        "points"_a,
        "status"_a = nb::none(),
        "point_mask"_a = nb::none(),
        "stream"_a = nb::none()
    );

    volume.def(StructureMembers()).def_prop_ro("revision", &Volume::GetRevision);
    volume.def_prop_ro("dtype", &FindVolumeDtype);
    volume.def_prop_ro("is_index", &Volume::IsIndex);
    volume.def_prop_ro("is_rebuildable", &Volume::IsRebuildable);

    volume.def("get_voxel_size", &Volume::GetVoxelSize);
    volume.def("get_tile_count", &Volume::GetTileCount);
    volume.def("get_voxel_count", &Volume::GetVoxelCount);
    volume.def("get_active_stats", &GetActiveStats, "stream"_a = nb::none());
    volume.def("get_rebuild_info", &Volume::GetRebuildInfo);
    volume.def("get_grid_info", &Volume::GetGridInfo);
    volume.def("get_feature_array_count", &Volume::GetFeatureArrayCount);
    volume.def("get_feature_array_info", &Volume::GetFeatureArrayInfo, "feature_index"_a);
    volume.def("feature_array", &GetFeatureArray, "feature_index"_a, "dtype"_a = nb::none());
    volume.def("get_tiles", &GetTiles, "out"_a = nb::none(), "stream"_a = nb::none());
    volume.def("get_voxels", &GetVoxels, "out"_a = nb::none(), "stream"_a = nb::none());

    volume.def("array", &Volume::GetArray);
}

}  // namespace chrono_compute::python

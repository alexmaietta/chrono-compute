// SPDX-License-Identifier: BSD-3-Clause
#include "chrono_compute/device/adapter.h"

#include <optional>

#include <nanobind/operators.h>
#include <nanobind/stl/optional.h>
#include <nanobind/stl/string.h>
#include <nanobind/stl/string_view.h>
#include <nanobind/stl/vector.h>

#include "bindings.h"

namespace chrono_compute::python {

using namespace nb::literals;

void BindDeviceAdapter(nb::module_& module) {
    nb::enum_<device::Backend>(module, "Backend")
        .value("CPU", device::Backend::Cpu)
        .value("VULKAN", device::Backend::Vulkan)
        .value("CUDA", device::Backend::Cuda)
        .value("HIP", device::Backend::Hip)
        .value("METAL", device::Backend::Metal);

    nb::enum_<device::Feature>(module, "Feature")
        .value("HOST_MEMORY_ACCESS", device::Feature::HostMemoryAccess)
        .value("HOST_MEMORY_IMPORT", device::Feature::HostMemoryImport)
        .value("FLOAT64", device::Feature::Float64)
        .value("INT64_ATOMICS", device::Feature::Int64Atomics)
        .value("FLOAT_ATOMICS", device::Feature::FloatAtomics)
        .value("DETERMINISTIC_FLOATS", device::Feature::DeterministicFloats)
        .value("DETERMINISTIC_DOUBLES", device::Feature::DeterministicDoubles)
        .value("STORAGE8_BIT", device::Feature::Storage8Bit)
        .value("STORAGE16_BIT", device::Feature::Storage16Bit)
        .value("NATIVE_GRAPHS", device::Feature::NativeGraphs)
        .value("EXTERNAL_MEMORY", device::Feature::ExternalMemory)
        .value("EXTERNAL_TIMELINES", device::Feature::ExternalTimelines)
        .value("RASTER", device::Feature::Raster)
        .value("PRESENT", device::Feature::Present)
        .value("MESH_SHADERS", device::Feature::MeshShaders)
        .value("RAY_QUERY", device::Feature::RayQuery)
        .value("ACCEL_STRUCTURES", device::Feature::AccelStructures)
        .value("RAY_TRACING_PIPELINE", device::Feature::RayTracingPipeline)
        .value("OPACITY_MICROMAPS", device::Feature::OpacityMicromaps)
        .value("CLUSTER_ACCELS", device::Feature::ClusterAccels)
        .value("PARTITIONED_ACCELS", device::Feature::PartitionedAccels)
        .value("SPHERE_ACCELS", device::Feature::SphereAccels)
        .value("COOPERATIVE_VECTORS", device::Feature::CooperativeVectors)
        .value("GPU_TIMESTAMPS", device::Feature::GpuTimestamps)
        .value("SPARSE_RESIDENCY", device::Feature::SparseResidency);

    nb::class_<device::Features>(module, "Features")
        .def(nb::init<>())
        .def(
            "__init__",
            [](device::Features* features, const std::vector<device::Feature>& listed) {
                new (features) device::Features();
                for (const device::Feature feature : listed) {
                    features->Add(feature);
                }
            },
            "features"_a)
        .def("add", &device::Features::Add, "feature"_a)
        .def("remove", &device::Features::Remove, "feature"_a)
        .def("has", &device::Features::Has, "feature"_a)
        .def("has_all", &device::Features::HasAll, "other"_a)
        .def("without", &device::Features::Without, "removed"_a)
        // NOLINTBEGIN(misc-redundant-expression)
        .def(nb::self == nb::self, nb::sig("def __eq__(self, arg: object, /) -> bool"))
        .def(nb::self != nb::self, nb::sig("def __ne__(self, arg: object, /) -> bool"));
    // NOLINTEND(misc-redundant-expression)

    nb::enum_<device::AdapterType>(module, "AdapterType")
        .value("DISCRETE", device::AdapterType::Discrete)
        .value("INTEGRATED", device::AdapterType::Integrated)
        .value("VIRTUAL", device::AdapterType::Virtual)
        .value("CPU", device::AdapterType::Cpu)
        .value("UNKNOWN", device::AdapterType::Unknown);

    nb::enum_<device::AddressSpace>(module, "AddressSpace")
        .value("HOST", device::AddressSpace::Host)
        .value("DEVICE", device::AddressSpace::Device);

    nb::class_<device::Limits>(module, "Limits")
        .def(nb::init<>())
        .def_rw("max_buffer_bytes", &device::Limits::maxBufferBytes)
        .def_rw("max_param_bytes", &device::Limits::maxParamBytes)
        .def_rw("max_group_threads", &device::Limits::maxGroupThreads)
        .def_rw("wave_sizes", &device::Limits::waveSizes)
        .def_rw("max_texture_size_1d", &device::Limits::maxTextureSize1D)
        .def_rw("max_texture_size_2d", &device::Limits::maxTextureSize2D)
        .def_rw("max_texture_size_3d", &device::Limits::maxTextureSize3D)
        .def_rw("max_texture_size_cube", &device::Limits::maxTextureSizeCube)
        .def_rw("max_texture_layers", &device::Limits::maxTextureLayers)
        .def_rw("max_samplers", &device::Limits::maxSamplers);

    nb::class_<device::AdapterInfo>(module, "AdapterInfo")
        .def(nb::init<>())
        .def_rw("backend", &device::AdapterInfo::backend)
        .def_rw("name", &device::AdapterInfo::name)
        .def_rw("alias", &device::AdapterInfo::alias)
        .def_rw("type", &device::AdapterInfo::type)
        .def_rw("address_space", &device::AdapterInfo::addressSpace)
        .def_prop_ro("uuid",
                     [](const device::AdapterInfo& adapter) {
                         return nb::bytes(adapter.uuid.data(), adapter.uuid.size());
                     })
        .def_prop_ro("luid",
                     [](const device::AdapterInfo& adapter) -> std::optional<nb::bytes> {
                         if (!adapter.luid) {
                             return std::nullopt;
                         }
                         return nb::bytes(adapter.luid->data(), adapter.luid->size());
                     })
        .def_rw("driver_version", &device::AdapterInfo::driverVersion)
        .def_rw("pci_bus_id", &device::AdapterInfo::pciBusId)
        .def_rw("memory_bytes", &device::AdapterInfo::memoryBytes)
        .def_rw("features", &device::AdapterInfo::features)
        .def_rw("limits", &device::AdapterInfo::limits);

    module.def("list_backends", &device::ListBackends);
    module.def("backend_name", &device::BackendName, "backend"_a);
    module.def("feature_name", &device::FeatureName, "feature"_a);
}

} // namespace chrono_compute::python

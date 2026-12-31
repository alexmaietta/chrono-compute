// SPDX-License-Identifier: BSD-3-Clause

#include <cstdint>
#include <optional>

#include <nanobind/nanobind.h>
#include <nanobind/stl/optional.h>

#include "chrono_compute/python/arguments.h"
#include "chrono_compute/python/arrays.h"
#include "chrono_compute/python/structures.h"
#include "chrono_compute/python/value_casters.h"
#include "chrono_compute/runtime/array/AnyArray.h"
#include "chrono_compute/runtime/array/Array.h"
#include "chrono_compute/runtime/core/Error.h"
#include "chrono_compute/runtime/device/Device.h"
#include "chrono_compute/runtime/module/SpatialStructure.h"

namespace nb = nanobind;
namespace python = chrono_compute::python;
using namespace nb::literals;
using namespace chrono_compute;

namespace {

class PointSet {
  public:
    explicit PointSet(const AnyArray& points)
        : m_points(points)
    {
    }

    uint64_t GetId() const
    {
        return m_points.GetPtr().address;
    }

    const Device& GetDevice() const
    {
        return m_points.GetDevice();
    }

    StructureContents ListContents() const
    {
        return {{m_points}, {}};
    }

  private:
    Array<Vec3> m_points;
};

}  // namespace

NB_MODULE(chrono_compute_test_extension, module)
{
    nb::module_::import_("chrono_compute");

    module.def("echo_vec3d", [](const Vec3d& vector) { return vector; }, "vector"_a);
    module.def("echo_mat22h", [](const Mat22h& matrix) { return matrix; }, "matrix"_a);
    module.def("echo_transformd", [](const Transformd& pose) { return pose; }, "pose"_a);

    module.def(
        "choose_stream",
        [](const std::optional<python::DeviceArgument>& device,
           const std::optional<Stream>& stream) {
            return python::ChooseStream(stream, python::ChooseDevice(device, stream));
        },
        "device"_a = nb::none(),
        "stream"_a = nb::none()
    );
    module.def(
        "find_dtype_class",
        [](const python::DtypeArgument& dtype) { return python::FindDtypeClass(dtype); },
        "dtype"_a
    );

    module.def(
        "import_floats",
        [](const python::ArrayArgument& values) {
            return python::ImportArray(values.value, {dtype_for<float>});
        },
        "values"_a
    );

    nb::class_<PointSet>(module, "PointSet")
        .def(nb::init<const AnyArray&>(), "points"_a)
        .def(python::StructureMembers());

    module.def("measure_array", [](const AnyArray& array) { return array.GetSize(); }, "array"_a);
    module.def("reject", [] { throw ArgumentError("Rejected in another module"); });
}
